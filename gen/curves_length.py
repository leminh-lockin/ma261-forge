"""Arc length, arc-length parameters, and curvature (Briggs, Sections 14.4–14.5).

Numerical checks differentiate the original coordinates.  Curvature checks use
the rate of change of the unit tangent, independently of cross-product answers.
"""

import mpmath as mp
import sympy as sp

from gen.core import Q, family, tex, vec


def _distinct(values):
    """All callers also reject their own geometric degeneracies."""
    return len({sp.simplify(v) for v in values}) == 5


def _speed(curve, t):
    return mp.sqrt(sum(mp.diff(f, t) ** 2 for f in curve))


def _length(curve, breaks):
    with mp.workdps(30):
        return sp.Float(str(mp.quad(lambda t: _speed(curve, t), breaks)), 25)


def _curvature(curve, t):
    """Definition ||dT/ds||; no cross product or graph curvature formula."""
    def tangent_component(i, u):
        return mp.diff(curve[i], u) / _speed(curve, u)

    turn = mp.sqrt(sum(mp.diff(lambda u: tangent_component(i, u), t) ** 2
                       for i in range(len(curve))))
    return turn / _speed(curve, t)


def _curvature_check(curve, t):
    with mp.workdps(30):
        return sp.Float(str(_curvature(curve, mp.mpf(t))), 25)


def _close(a, b):
    return abs(mp.mpf(str(sp.N(a, 25))) - b) < mp.mpf("1e-18") * max(1, abs(b))


def _pair_options(values, first, second):
    return [rf"$({first},\,{second})=({tex(v[0])},\,{tex(v[1])})$" for v in values]


def _pair_check(curve, values):
    """Test both entries of every proposed constant (speed, curvature) pair."""
    def check():
        with mp.workdps(30):
            measured = [(_speed(curve, u), _curvature(curve, u))
                        for u in (mp.mpf("0.2"), mp.mpf("0.7"))]
            return [all(_close(v[0], speed) and _close(v[1], kappa)
                        for speed, kappa in measured) for v in values]
    return check


@family("curves_length.polynomial_speed", ["arc-length"], 3, "compute", 150,
        "A perfect square hidden in the speed")
def polynomial_speed(rng):
    t = sp.Symbol("t", real=True)
    while True:
        a, b = rng.randint(1, 4), rng.randint(2, 4)
        r = sp.Tuple(a * (t - t**3 / 3), a * t**2, 0)
        answer = a * (b + sp.Rational(b**3, 3))
        wrong = [sp.sqrt(sum(c.subs(t, b)**2 for c in r)),
                 a**2 * (b + sp.Rational(2 * b**3, 3) + sp.Rational(b**5, 5)),
                 a * abs(b - sp.Rational(b**3, 3)), b * answer]
        if _distinct([answer, *wrong]) and all(v > 0 for v in wrong):
            break
    curve = (lambda u: a * (u - u**3 / 3), lambda u: a * u**2, lambda u: 0)
    k = "" if a == 1 else str(a)
    return Q(
        stem=rf"Find the length traveled along $\mathbf r(t)={vec(r)}$ as $t$ increases from $0$ to ${b}$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This measures the endpoint chord instead of the curved path."),
                     (wrong[1], "formula", "This integrates squared speed after omitting the square root."),
                     (wrong[2], "coordinates", "This keeps only the size of the net change in the first coordinate."),
                     (wrong[3], "formula", "This multiplies the definite integral by the interval length again.")],
        solution=[rf"$\mathbf r'(t)={vec([a * (1-t**2), 2*a*t, 0])}$.",
                  rf"The speed is ${k}\sqrt{{(1-t^2)^2+4t^2}}={k}\sqrt{{(1+t^2)^2}}={k}(1+t^2)$.",
                  rf"$L=\int_0^{{{b}}}{k}(1+t^2)\,dt={k}\left[t+\tfrac{{t^3}}{{3}}\right]_0^{{{b}}}={tex(answer)}$."],
        idea="Simplify the squared speed before integrating; it may be a perfect square.",
        hints=["Differentiate each coordinate and form the squared speed.",
               r"Compare $(1-t^2)^2+4t^2$ with $(1+t^2)^2$."],
        check=lambda: _length(curve, [0, b]))


@family("curves_length.helix_turns", ["arc-length"], 2, "compute", 120,
        "Length over complete helical turns")
def helix_turns(rng):
    t = sp.Symbol("t", real=True)
    while True:
        radius, rise, h = rng.choice([(3, 4, 5), (5, 12, 13), (8, 6, 10)])
        w, turns = rng.randint(2, 4), rng.randint(1, 3)
        end = 2 * sp.pi * turns / w
        answer = 2 * sp.pi * turns * h
        wrong = [2 * sp.pi * turns * radius, 2 * sp.pi * turns * rise,
                 2 * sp.pi * turns * h**2, answer / w]
        if _distinct([answer, *wrong]):
            break
    r = [radius * sp.cos(w*t), radius * sp.sin(w*t), rise*w*t]
    curve = (lambda u: radius * mp.cos(w*u), lambda u: radius * mp.sin(w*u),
             lambda u: rise*w*u)

    def check():
        with mp.workdps(30):
            return _length(curve, [0, 2 * mp.pi * turns / w])

    return Q(
        stem=rf"For $\mathbf r(t)={vec(r)}$, find the length traveled as $t$ increases from $0$ to ${tex(end)}$ ({turns} complete turn{'s' if turns > 1 else ''}).",
        answer=answer,
        distractors=[(wrong[0], "coordinates", "This counts only the circular projection and ignores the vertical motion."),
                     (wrong[1], "coordinates", "This counts only the vertical rise and ignores the circular motion."),
                     (wrong[2], "calculation", rf"This leaves out the square root, using ${radius}^2+{rise}^2$ in place of $\sqrt{{{radius}^2+{rise}^2}}$."),
                     (wrong[3], "formula", "This uses the shorter time interval but omits the angular rate in the speed.")],
        solution=[rf"$\mathbf r'(t)={vec([sp.diff(c, t) for c in r])}$.",
                  rf"Since $\sin^2+\cos^2=1$, the speed is constant: ${w}\sqrt{{{radius}^2+{rise}^2}}={w*h}$.",
                  rf"$L=({w*h})\left({tex(end)}\right)={tex(answer)}$."],
        idea="The helix speed combines its horizontal and vertical speeds by the Pythagorean theorem.",
        hints=["Differentiate all three coordinates.", "Multiply the constant speed by the given time interval."],
        check=check)


@family("curves_length.retracing", ["arc-length"], 2, "find-error", 90,
        "Retracing counts toward traveled length")
def retracing(rng):
    t = sp.Symbol("t", real=True)
    while True:
        a, b, h = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)])
        scale = rng.randint(1, 3)
        a, b, h = a*scale, b*scale, h*scale
        values = list(map(sp.sympify, [4*h, 0, 2*h, 2*sp.pi*h, 8*h]))
        if _distinct(values):
            break
    options = [rf"$L={tex(v)}$" for v in values]
    curve = (lambda u: a*mp.sin(u), lambda u: b*mp.sin(u), lambda u: 0)

    def check():
        with mp.workdps(30):
            length = _length(curve, [0, mp.pi/2, 3*mp.pi/2, 2*mp.pi])
            return [_close(v, mp.mpf(str(length))) for v in values]

    return Q(
        stem=rf"A particle follows $\mathbf r(t)={vec([a*sp.sin(t), b*sp.sin(t), 0])}$ for $0\le t\le2\pi$ as $t$ increases. A student reports zero length because the endpoints agree. What is the total length traveled, counting every retracing?",
        answer=options[0],
        distractors=[(options[1], "concept", "This confuses zero displacement with zero distance traveled."),
                     (options[2], "concept", "This counts the geometric segment only once and omits its retracing."),
                     (options[3], "formula", "This treats the maximum speed as constant for the entire time interval."),
                     (options[4], "misread", "This counts four traversals of the full segment instead of two.")],
        solution=[rf"The particle visits $\mathbf0$, ${vec([a,b,0])}$, ${vec([-a,-b,0])}$, then $\mathbf0$.",
                  rf"The successive distances are ${h}$, ${2*h}$, and ${h}$, so $L={4*h}$."],
        idea="Arc length counts all motion, including motion back along the same segment.",
        hints=[r"Locate the particle at $t=0,\pi/2,3\pi/2,2\pi$.", "Add the distances between successive turning points."],
        check=check)


@family("curves_length.integral_choice", ["arc-length"], 2, "theorem-choice", 100,
        "Choose the scalar arc-length integral")
def integral_choice(rng):
    t = sp.Symbol("t", nonnegative=True)
    while True:
        a, b, end = rng.randint(2, 4), rng.randint(2, 5), rng.randint(1, 2)
        squared = 1 + a*a*t**4 + b*b*t**2
        integrands = [sp.sqrt(squared), sp.sqrt(t**2 + a*a*t**6/9 + b*b*t**4/4),
                      squared, 1 + a*t**2 + b*t, sp.sqrt(1 + a*t**2 + b*t)]
        if _distinct([v.subs(t, sp.Rational(1, 2)) for v in integrands]):
            break
    shown = [rf"\left({tex(v)}\right)" if v.is_Add else tex(v) for v in integrands]
    options = [rf"$L=\int_0^{{{end}}}{v}\,dt$" for v in shown]
    curve = (lambda u: u, lambda u: a*u**3/3, lambda u: b*u**2/2)

    def check():
        # Numerically integrate derivatives of the original coordinates, then
        # test every proposed integral over several subintervals.
        with mp.workdps(30):
            intervals = [(mp.mpf("0"), mp.mpf("0.4")),
                         (mp.mpf("0.4"), mp.mpf(end))]
            lengths = [mp.mpf(str(_length(curve, [lo, hi]))) for lo, hi in intervals]
            fs = [sp.lambdify(t, v, "mpmath") for v in integrands]
            return [all(abs(mp.quad(f, [lo, hi]) - length) < mp.mpf("1e-20")
                        for (lo, hi), length in zip(intervals, lengths)) for f in fs]

    return Q(
        stem=rf"For $\mathbf r(t)={vec([t,a*t**3/3,b*t**2/2])}$ on $0\le t\le {end}$, traversed with increasing $t$, which integral uses the correct speed to give its arc length?",
        answer=options[0],
        distractors=[(options[1], "formula", "This integrates distance from the origin instead of speed."),
                     (options[2], "formula", "This omits the square root in the velocity magnitude."),
                     (options[3], "formula", "This adds coordinate speeds instead of using the Euclidean norm."),
                     (options[4], "algebra", "This takes the square root of a sum of unsquared velocity components.")],
        solution=[rf"$\mathbf r'(t)={vec([1,a*t**2,b*t])}$, and arc length integrates its magnitude.", options[0]],
        idea="The arc-length integrand is the norm of velocity, not the norm of position.",
        hints=["Differentiate the position vector first.", "Use the square root of the sum of the squared velocity components."],
        check=check)


@family("curves_length.line_parameter", ["arc-parameter"], 1, "substitution", 100,
        "Arc-length parameter of a ray")
def line_parameter(rng):
    s, t = sp.symbols("s t", nonnegative=True)
    while True:
        a, b, h = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13)])
        v = sp.Matrix([rng.choice([-1, 1])*a, b, 0])
        p = sp.Matrix([rng.randint(1, 3), rng.randint(-3, 3), rng.randint(1, 3)])
        candidates = [p+s*v/h, p+s*v, p+s*v/h**2, p-s*v/h, p/h+s*v/h]
        if _distinct([sp.Tuple(*q) for q in candidates]):
            break
    options = [rf"$\mathbf r(s)={vec(q)},\quad s\ge0$" for q in candidates]

    def check():
        results = []
        for q in candidates:
            velocity = q.diff(s)
            results.append(bool(q.subs(s, 0) == p and velocity.dot(velocity) == 1
                                and velocity.cross(v).is_zero_matrix
                                and velocity.dot(v) > 0))
        return results

    return Q(
        stem=rf"The ray $\mathbf r(t)={vec(p+t*v)}$, $t\ge0$, is traversed with increasing $t$. Choose its arc-length parametrization with $s=0$ at $t=0$ and the same orientation.",
        answer=options[0],
        distractors=[(options[1], "concept", "This assumes that every constant-speed parameter is an arc-length parameter."),
                     (options[2], "formula", "This divides the direction vector by its squared length instead of its length."),
                     (options[3], "orientation", "This reverses the required orientation and follows the opposite ray."),
                     (options[4], "coordinates", "This scales the starting point as well as the direction vector.")],
        solution=[rf"The original speed is $\lVert\mathbf r'(t)\rVert={h}$, so $s={h}t$ and $t=s/{h}$.", options[0]],
        idea="Normalize the direction vector and preserve the starting point and orientation.",
        hints=["Compute the length of the constant velocity vector.", "Only the displacement from the starting point should be rescaled."],
        check=check)


@family("curves_length.nonlinear_arc_map", ["arc-parameter"], 2, "compute", 120,
        "Arc length from a nonzero starting parameter")
def nonlinear_arc_map(rng):
    t = sp.Symbol("t", real=True)
    while True:
        a, b, h = rng.choice([(3, 4, 5), (5, 12, 13), (8, 6, 10)])
        c = rng.randint(1, 3)
        answer = h*(t**2-c**2)
        wrong = [h*(t-c), h*t**2, sp.Rational(h, 2)*(t**2-c**2), h**2*(t**2-c**2)]
        if _distinct([answer, *wrong]):
            break
    direction = sp.Matrix([a, b, 0])
    displacement = (t**2-c**2)*direction
    # The curve stays on a ray: its oriented endpoint projection is its length.
    check = displacement.dot(direction) / sp.sqrt(direction.dot(direction))
    return Q(
        stem=rf"Let $\mathbf r(t)={vec([a*t**2,b*t**2,0])}$ for $t\ge {c}$. Find $s(t)$, the arc length measured from $t={c}$ in the direction of increasing $t$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This treats the changing speed as a constant equal to the direction vector's length."),
                     (wrong[1], "misread", "This measures from parameter zero instead of the specified starting parameter."),
                     (wrong[2], "calculation", "This omits the factor two when differentiating the squared parameter."),
                     (wrong[3], "formula", "This uses the squared norm of the direction vector in place of its norm.")],
        solution=[rf"$\mathbf r'(t)={vec([2*a*t, 2*b*t, 0])}$, so $\lVert\mathbf r'(t)\rVert=2|t|\sqrt{{{a}^2+{b}^2}}$.",
                  rf"Since $t\ge {c}>0$, the speed is ${2*h}t$.",
                  rf"$s(t)=\int_{{{c}}}^t {2*h}u\,du={tex(answer)}$."],
        idea="An arc-length function must vanish at its specified starting parameter.",
        hints=["Use the given positive domain when simplifying the speed.", "Keep the stated lower limit in the definite integral."],
        check=check)


@family("curves_length.unit_speed_circle", ["arc-parameter"], 2, "concept", 90,
        "Constant speed is not always unit speed")
def unit_speed_circle(rng):
    s = sp.Symbol("s", real=True)
    while True:
        radius = rng.randint(3, 7)
        phase = rng.choice([0, sp.pi/2, sp.pi, 3*sp.pi/2])
        x0, y0 = rng.randint(-2, 2), rng.randint(-2, 2)
        rates = [sp.Rational(1, radius), sp.Integer(1), sp.Integer(radius),
                 sp.Rational(1, radius**2), sp.Rational(2, radius)]
        if _distinct(rates):
            break
    candidates = [sp.Tuple(x0+radius*sp.cos(k*s+phase),
                           y0+radius*sp.sin(k*s+phase), 0) for k in rates]
    options = [rf"$\mathbf r(s)={vec(q)}$" for q in candidates]

    def check():
        # Differentiate each proposed parametrization, including the wrong ones.
        return [bool(sp.trigsimp(sum(sp.diff(c, s)**2 for c in q)) == 1)
                for q in candidates]

    return Q(
        stem=rf"Each option traces the circle of radius ${radius}$ centered at $({x0},{y0},0)$ counterclockwise as $s$ increases, with $s\in\mathbb R$. Which has $s$ as an arc-length parameter (unit speed)?",
        answer=options[0],
        distractors=[(options[1], "concept", "This mistakes the angle parameter for arc length on a nonunit circle."),
                     (options[2], "formula", "This multiplies the angle by the radius instead of dividing by it."),
                     (options[3], "formula", "This divides the angle by the squared radius and makes the speed too small."),
                     (options[4], "concept", "This accepts a constant speed of two instead of requiring speed one.")],
        solution=[rf"For angular rate $k>0$, the speed is ${radius}k$.",
                  rf"Unit speed requires $k=1/{radius}$.", options[0]],
        idea="An arc-length parameter measures distance, so its speed must be exactly one.",
        hints=["Differentiate the sine and cosine, including their inner factors.", "A constant speed must equal one to qualify."],
        check=check)


@family("curves_length.circle_curvature", ["curvature"], 1, "compute", 75,
        "Curvature of a translated circle")
def circle_curvature(rng):
    t = sp.Symbol("t", real=True)
    while True:
        radius, w, height = rng.randint(2, 7), rng.randint(2, 4), rng.randint(-3, 3)
        answer = sp.Rational(1, radius)
        wrong = [sp.Integer(radius), sp.Rational(1, radius**2),
                 sp.Rational(w, radius), sp.Rational(w*w, radius)]
        if _distinct([answer, *wrong]):
            break
    r = [radius*sp.cos(w*t), radius*sp.sin(w*t), height]
    curve = (lambda u: radius*mp.cos(w*u), lambda u: radius*mp.sin(w*u), lambda u: height)
    return Q(
        stem=rf"Find the curvature of $\mathbf r(t)={vec(r)}$, $t\in\mathbb R$, traversed with increasing $t$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This reports the radius of curvature rather than its reciprocal."),
                     (wrong[1], "formula", "This takes the reciprocal of the squared radius."),
                     (wrong[2], "concept", "This incorrectly lets curvature scale with angular speed."),
                     (wrong[3], "formula", "This divides acceleration magnitude by squared radius instead of squared speed.")],
        solution=[rf"This is a circle of radius ${radius}$ in the plane $z={height}$.",
                  rf"A circle has curvature equal to the reciprocal of its radius: $\kappa={tex(answer)}$."],
        idea="A circle's curvature depends on its radius, not its height or traversal speed.",
        hints=["Identify the radius of the circular trace.", "Curvature is the reciprocal of the radius of the osculating circle."],
        check=lambda: _curvature_check(curve, "0.3"))


@family("curves_length.helix_curvature", ["curvature"], 3, "compute", 150,
        "Curvature of a circular helix")
def helix_curvature(rng):
    t = sp.Symbol("t", real=True)
    while True:
        radius, rise, h = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (8, 6, 10)])
        w = rng.randint(1, 3)
        answer = sp.Rational(radius, h*h)
        wrong = [sp.Rational(1, radius), sp.Rational(rise, h*h),
                 sp.Rational(w*radius, h), sp.Rational(radius, h**3)]
        if _distinct([answer, *wrong]):
            break
    r = [radius*sp.cos(w*t), radius*sp.sin(w*t), rise*w*t]
    curve = (lambda u: radius*mp.cos(w*u), lambda u: radius*mp.sin(w*u), lambda u: rise*w*u)
    return Q(
        stem=rf"Find the curvature of the helix $\mathbf r(t)={vec(r)}$ for $t\in\mathbb R$, oriented by increasing $t$.",
        answer=answer,
        distractors=[(wrong[0], "coordinates", "This uses the curvature of the circular projection and ignores the rise."),
                     (wrong[1], "formula", "This swaps the circular radius and the rise coefficient in the numerator."),
                     (wrong[2], "formula", "This divides the cross-product magnitude by speed squared instead of speed cubed."),
                     (wrong[3], "formula", "This drops the hypotenuse factor from the cross-product magnitude after canceling the angular rate.")],
        solution=[rf"$\mathbf r'(t)={vec([sp.diff(c, t) for c in r])}$ and $\mathbf r''(t)={vec([sp.diff(c, t, 2) for c in r])}$.",
                  rf"$\mathbf r'\times\mathbf r''={vec([rise*radius*w**3*sp.sin(w*t), -rise*radius*w**3*sp.cos(w*t), radius**2*w**3])}$.",
                  rf"The speed is ${w*h}$, and $\lVert\mathbf r'\times\mathbf r''\rVert={w**3*radius*h}$.",
                  rf"$\kappa=\dfrac{{\lVert\mathbf r'\times\mathbf r''\rVert}}{{\lVert\mathbf r'\rVert^3}}={tex(answer)}$."],
        idea="The vertical rise reduces the helix's curvature relative to its circular projection.",
        hints=["Compute velocity and acceleration before forming their cross product.", "Divide the cross-product magnitude by the cube of the speed."],
        check=lambda: _curvature_check(curve, "0.4"))


@family("curves_length.graph_curvature", ["curvature"], 2, "compute", 120,
        "Curvature of a plane graph at a sloping point")
def graph_curvature(rng):
    x = sp.Symbol("x", real=True)
    while True:
        a, b, c = rng.randint(2, 6), rng.randint(1, 3), rng.randint(-3, 3)
        answer = sp.Integer(a) / (1+b*b)**sp.Rational(3, 2)
        wrong = [sp.Integer(a), sp.Rational(a, 1+b*b), a/sp.sqrt(1+b*b), 1/answer]
        if _distinct([answer, *wrong]):
            break
    f = a*x**2/2 + b*x + c
    curve = (lambda u: u, lambda u: a*u**2/2 + b*u + c)
    return Q(
        stem=rf"The graph $y={tex(f)}$, $x\in\mathbb R$, is traversed with increasing $x$. Find its curvature at $x=0$.",
        answer=answer,
        distractors=[(wrong[0], "formula", "This uses the second derivative alone and ignores the nonzero slope."),
                     (wrong[1], "formula", "This uses exponent one instead of three halves in the denominator."),
                     (wrong[2], "formula", "This uses exponent one half instead of three halves in the denominator."),
                     (wrong[3], "concept", "This reports the radius of curvature instead of curvature.")],
        solution=[rf"At $x=0$, $y'={b}$ and $y''={a}$.",
                  rf"$\kappa=\dfrac{{|y''|}}{{(1+(y')^2)^{{3/2}}}}={tex(answer)}$."],
        idea="Graph curvature measures bending per unit distance and therefore includes a slope correction.",
        hints=["Find the first two derivatives at the specified point.", r"Use $\kappa=|y''|/(1+(y')^2)^{3/2}$."],
        check=lambda: _curvature_check(curve, "0"))


@family("curves_length.reverse_reparametrization", ["curvature", "arc-parameter"], 4,
        "sign-orientation", 120, "Reversing and rescaling time")
def reverse_reparametrization(rng):
    while True:
        radius, rate = rng.randint(2, 7), rng.randint(2, 4)
        phase = rng.choice([0, sp.pi/2, sp.pi, 3*sp.pi/2])
        values = [sp.Tuple(rate*radius, sp.Rational(1, radius)),
                  sp.Tuple(-rate*radius, sp.Rational(1, radius)),
                  sp.Tuple(radius, sp.Rational(1, radius)),
                  sp.Tuple(rate*radius, sp.Rational(rate, radius)),
                  sp.Tuple(rate*radius, sp.Rational(1, rate*radius))]
        if _distinct(values):
            break
    options = _pair_options(values, "v", r"\kappa")
    # Convert the exact phase inside the current high-precision context.
    phase_factor = phase / sp.pi
    def angle(u):
        return -rate*u + mp.mpf(int(sp.numer(phase_factor)))/int(sp.denom(phase_factor))*mp.pi
    curve = (lambda u: radius*mp.cos(angle(u)), lambda u: radius*mp.sin(angle(u)), lambda u: 0)
    t = sp.Symbol("t", real=True)
    r = [radius*sp.cos(t+phase), radius*sp.sin(t+phase), 0]
    return Q(
        stem=rf"Let $\mathbf r(t)={vec(r)}$ for $t\in\mathbb R$. Define $\mathbf q(u)=\mathbf r(-{rate}u)$, $u\in\mathbb R$, traversed with increasing $u$ (clockwise). Which pair gives its speed $v=\lVert\mathbf q'(u)\rVert$ and its ordinary, unsigned curvature $\kappa$?",
        answer=options[0],
        distractors=[(options[1], "sign", "This makes speed negative when the orientation is reversed."),
                     (options[2], "formula", "This omits the time-scaling factor from speed."),
                     (options[3], "concept", "This scales curvature by the same factor as speed."),
                     (options[4], "concept", "This treats the time-scaling factor as an increase in the circle's radius.")],
        solution=[rf"The chain rule multiplies the original speed ${radius}$ by $|-{rate}|={rate}$.",
                  rf"The trace is still the same radius-${radius}$ circle, so its unsigned curvature is unchanged.", options[0]],
        idea="A regular change of time can change speed and orientation while preserving unsigned curvature.",
        hints=["Speed is a magnitude, so the chain-rule factor enters through its absolute value.", "Determine whether the geometric circle has changed."],
        check=_pair_check(curve, values))


@family("curves_length.unit_speed_orthogonality", ["arc-parameter", "curvature"], 3,
        "theorem-choice", 120, "Acceleration under an arc-length parameter")
def unit_speed_orthogonality(rng):
    s = sp.Symbol("s", real=True)
    while True:
        radius, rise, h = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (8, 6, 10)])
        shift = rng.randint(-3, 3)
        kappa = sp.Rational(radius, h*h)
        values = [sp.Integer(0), kappa, kappa**2, -kappa**2, sp.Integer(1)]
        if _distinct(values):
            break
    r = sp.Matrix([radius*sp.cos(s/h), radius*sp.sin(s/h), sp.Rational(rise, h)*s+shift])
    options = [rf"$\mathbf r'(s)\cdot\mathbf r''(s)={tex(v)}$" for v in values]

    def check():
        # Direct component differentiation, independent of differentiating ||r'||²=1.
        measured = sp.trigsimp(r.diff(s).dot(r.diff(s, 2)))
        return [bool(sp.simplify(measured-v) == 0) for v in values]

    return Q(
        stem=rf"The helix $\mathbf r(s)={vec(r)}$, $s\in\mathbb R$, has unit speed and is oriented by increasing arc-length parameter $s$. Its curvature is $\kappa={tex(kappa)}$. Which identity holds for all $s$?",
        answer=options[0],
        distractors=[(options[1], "concept", "This confuses acceleration magnitude with its component along the unit tangent."),
                     (options[2], "formula", "This substitutes the squared acceleration magnitude for the tangential dot product."),
                     (options[3], "formula", "This uses the identity for the dot product of the first and third derivatives instead."),
                     (options[4], "misread", "This confuses the velocity dotted with itself with velocity dotted with acceleration.")],
        solution=[r"Unit speed gives $\mathbf r'(s)\cdot\mathbf r'(s)=1$.",
                  r"Differentiating gives $2\mathbf r'(s)\cdot\mathbf r''(s)=0$.", options[0]],
        idea="At unit speed, acceleration changes direction only and is perpendicular to velocity.",
        hints=["Write unit speed as an equation involving a dot product.", "Differentiate that equation using the product rule."],
        check=check)


@family("curves_length.inward_offset", ["curvature", "arc-parameter"], 5,
        "unfamiliar", 180, "A normal offset changes the arc-length scale")
def inward_offset(rng):
    s = sp.Symbol("s", real=True)
    while True:
        radius = rng.randint(4, 9)
        distance = rng.randint(1, radius-2)
        reduced = radius-distance
        values = [sp.Tuple(sp.Rational(reduced, radius), sp.Rational(1, reduced)),
                  sp.Tuple(1, sp.Rational(1, radius)),
                  sp.Tuple(sp.Rational(radius+distance, radius), sp.Rational(1, radius+distance)),
                  sp.Tuple(sp.Rational(reduced, radius), sp.Rational(1, radius)),
                  sp.Tuple(1, sp.Rational(1, reduced))]
        if reduced > 0 and _distinct(values):
            break
    options = _pair_options(values, r"\lVert\mathbf q'(s)\rVert", r"\kappa_{\mathbf q}")
    r = [radius*sp.cos(s/radius), radius*sp.sin(s/radius)]
    d = "" if distance == 1 else distance
    normal = [-sp.cos(s/radius), -sp.sin(s/radius)]
    # Keep r + d N in the checker instead of using the reduced-radius answer.
    curve = (lambda u: radius*mp.cos(u/radius) - distance*mp.cos(u/radius),
             lambda u: radius*mp.sin(u/radius) - distance*mp.sin(u/radius))
    return Q(
        stem=rf"For $s\in\mathbb R$, the unit-speed plane circle $\mathbf r(s)={vec(r)}$ has inward unit normal $\mathbf N(s)={vec(normal)}$. Define $\mathbf q(s)=\mathbf r(s)+{d}\mathbf N(s)$. Traverse both curves with increasing $s$ (counterclockwise). Which pair gives the speed of $\mathbf q$ with respect to this same $s$ and the unsigned curvature of $\mathbf q$?",
        answer=options[0],
        distractors=[(options[1], "concept", "This assumes that a normal offset preserves both speed and curvature."),
                     (options[2], "orientation", "This uses the outward normal and increases the radius instead of decreasing it."),
                     (options[3], "concept", "This changes the speed but incorrectly keeps the original circle's curvature."),
                     (options[4], "concept", "This assumes the original arc-length parameter remains arc length on the offset curve.")],
        solution=[rf"Combining the coordinates gives $\mathbf q(s)={vec([reduced*sp.cos(s/radius),reduced*sp.sin(s/radius)])}$, a circle of radius ${reduced}$.",
                  rf"Its angular rate is still $1/{radius}$, so its speed is ${tex(values[0][0])}$; the reciprocal radius gives its curvature.", options[0]],
        idea="Moving a curve in its normal direction changes the trace; the old arc-length parameter need not remain unit speed.",
        hints=["Combine the sine and cosine coefficients in the offset curve.", "Use its new radius for curvature and its unchanged angular rate for speed."],
        check=_pair_check(curve, values))
