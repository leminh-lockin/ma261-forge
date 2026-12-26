"""Partial derivatives and the chain rule (Briggs, sections 15.3--15.4).

Every checker uses a definition, a different representation, or a numerical
derivative.  String options retain their mathematical objects for checking.
"""

import mpmath as mp
import sympy as sp

from gen.core import Q, family, nz, tex


x, y, z, t = sp.symbols("x y z t", real=True)


def _distinct(options):
    """All generated numeric answers here are exact numbers or exact tuples."""
    return len(set(options)) == 5


def _wrong(values, explanations):
    return [(value, category, reason)
            for value, (category, reason) in zip(values, explanations)]


@family("pd_partials.polynomial_partials", ["partials"], 1, "compute", 90,
        "Hold the other variable fixed")
def polynomial_partials(rng):
    while True:
        a, b, c = [nz(rng, -3, 3) for _ in range(3)]
        p, q = [nz(rng, -2, 2) for _ in range(2)]
        f = a*x**2*y + b*y**2 + c*x
        fx, fy = 2*a*p*q+c, a*p**2+2*b*q
        answer = sp.Tuple(fx, fy)
        wrong = [sp.Tuple(fy, fx), sp.Tuple(a*p*q+c, a*p**2+b*q),
                 sp.Tuple(fx, 2*b*q), sp.Tuple(fx+fy, fx+fy)]
        if fx and fy and _distinct([answer, *wrong]):
            break
    h = sp.Symbol("h", real=True)
    base = f.subs({x: p, y: q})
    check = sp.Tuple(
        sp.limit((f.subs({x: p+h, y: q})-base)/h, h, 0),
        sp.limit((f.subs({x: p, y: q+h})-base)/h, h, 0))
    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. Find $(f_x({p},{q}),f_y({p},{q}))$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("misread", "This reverses the requested order of the two partial derivatives."),
            ("formula", "This omits the factor of two when differentiating each squared variable."),
            ("concept", "This incorrectly treats the term containing both variables as constant when differentiating in y."),
            ("concept", "This lets both variables change in each partial derivative.")]),
        solution=[rf"Holding $y$ fixed gives $f_x={tex(2*a*x*y+c)}$; holding $x$ fixed gives $f_y={tex(a*x**2+2*b*y)}$.",
                  rf"At $({p},{q})$, the ordered pair is ${tex(answer)}$."],
        idea="A partial derivative changes one variable and holds the others fixed.",
        hints=["Differentiate before substituting the point.", "A fixed variable still acts as a coefficient."],
        check=check)


@family("pd_partials.coordinate_slice", ["partials"], 2, "equivalent", 75,
        "Recognize the correct coordinate slice")
def coordinate_slice(rng):
    while True:
        a, b, c = [nz(rng, -3, 3) for _ in range(3)]
        p, q = [nz(rng, -2, 2) for _ in range(2)]
        f = a*x**2*y+b*y**2+c*x
        paths = [(p+t, sp.Integer(q)), (sp.Integer(p), q+t),
                 (p+t, q+t), (p+2*t, sp.Integer(q)), (p-t, sp.Integer(q))]
        slices = [sp.expand(f.subs({x: u, y: v}, simultaneous=True)) for u, v in paths]
        slopes = [s.coeff(t, 1) for s in slices]
        if all(slopes) and _distinct(slopes):
            break
    options = [rf"$g(t)=f\!\left({tex(u)},{tex(v)}\right)$" for u, v in paths]

    def check():
        target = sp.limit((f.subs({x: p+t, y: q})-f.subs({x: p, y: q}))/t, t, 0)
        return [bool(sp.simplify(sp.diff(s, t).subs(t, 0)-target) == 0) for s in slices]

    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$, and let $t$ be real near $0$. Which choice has $g'(0)=f_x({p},{q})$?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("coordinates", "This changes y while holding x fixed, so it gives the other partial derivative."),
            ("concept", "This changes both coordinates and adds their contributions."),
            ("formula", "This moves twice as fast in the x direction and doubles the derivative."),
            ("sign", "This moves in the negative x direction and reverses the derivative's sign.")]),
        solution=[rf"For $f_x({p},{q})$, increase the first coordinate at unit rate from ${p}$ (so $x={tex(p+t)}$) and keep the second fixed at ${q}$.",
                  options[0]],
        idea="Coordinate slices turn partial derivatives into ordinary one-variable derivatives.",
        hints=["Which coordinate is held fixed in the definition of a partial derivative?", "Check both the direction and the speed of the changing coordinate."],
        check=check)


@family("pd_partials.third_mixed", ["higher-partials"], 2, "order-change", 120,
        "A third-order mixed partial")
def third_mixed(rng):
    while True:
        a, b, c = [nz(rng, -3, 3) for _ in range(3)]
        m, n = rng.choice([3, 4]), rng.choice([2, 3])
        p, q = rng.choice([1, 2]), nz(rng, -2, 2)
        f = a*x**m*y**n+b*x**2+c*y**3
        answer = sp.Integer(a*m*(m-1)*n*p**(m-2)*q**(n-1))
        wrong = [sp.Integer(a*m*n*p**(m-1)*q**(n-1)),
                 sp.Integer(a*m*n*(n-1)*p**(m-1)*q**(n-2)), answer/n, -answer]
        if _distinct([answer, *wrong]):
            break
    h, k = sp.symbols("h k", real=True)
    # A Taylor coefficient, not repeated differentiation of the monomial.
    shifted = sp.Poly(f.subs({x: p+h, y: q+k}), h, k)
    check = 2*shifted.coeff_monomial(h**2*k)
    return Q(
        stem=rf"For $f(x,y)={tex(f)}$ on $\mathbb R^2$, find $f_{{xxy}}({p},{q})$. Here $f_{{xxy}}=\partial_y(\partial_x(\partial_x f))$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("misread", "This differentiates only once in x and once in y."),
            ("misread", "This takes one x derivative and two y derivatives."),
            ("formula", "This drops the exponent multiplier from the y derivative."),
            ("sign", "This incorrectly changes the sign when switching the order of differentiation.")]),
        solution=[rf"Since $f$ is a polynomial, Clairaut's theorem gives $f_{{xxy}}=f_{{yxx}}$; differentiating first in $y$ eliminates the $x$-only term and gives $f_y={tex(sp.diff(f, y))}$.",
                  rf"Differentiating twice in $x$ eliminates the $y$-only term, leaving $f_{{xxy}}={tex(a*m*(m-1)*n*x**(m-2)*y**(n-1))}$.",
                  rf"At $({p},{q})$, $f_{{xxy}}({p},{q})={tex(answer)}$."],
        idea="For a polynomial, mixed derivatives can be taken in any order, but the number of derivatives in each variable matters.",
        hints=["Count the number of x and y derivatives separately.", "Which terms disappear as soon as you differentiate in the other variable?"],
        check=check)


@family("pd_partials.mixed_at_origin", ["higher-partials"], 4, "invalid-use", 180,
        "Mixed partials need not agree")
def mixed_at_origin(rng):
    while True:
        a, k = nz(rng, -3, 3), rng.randint(1, 4)
        pairs = [sp.Tuple(a-k, a+k), sp.Tuple(a+k, a-k), sp.Tuple(a, a),
                 sp.Tuple(a+k, a+k), sp.Tuple(a-k, a-k)]
        if a != k and a != -k and _distinct(pairs):
            break
    off = a*x*y+k*x*y*(x**2-y**2)/(x**2+y**2)
    options = [rf"$(f_{{xy}}(0,0),f_{{yx}}(0,0))={tex(pair)}$" for pair in pairs]

    def check():
        # Compute the first derivatives on the axes by difference quotients.
        u, v = sp.symbols("u v", nonzero=True, real=True)
        fx_on_y = sp.limit(off.subs({x: t, y: v})/t, t, 0)
        fy_on_x = sp.limit(off.subs({x: u, y: t})/t, t, 0)
        observed = sp.Tuple(sp.limit(fx_on_y/v, v, 0), sp.limit(fy_on_x/u, u, 0))
        return [bool(pair == observed) for pair in pairs]

    return Q(
        stem=rf"On $\mathbb R^2$, define $f(0,0)=0$ and $f(x,y)={tex(off)}$ when $(x,y)\ne(0,0)$. Use $f_{{xy}}=\partial_y(f_x)$ and $f_{{yx}}=\partial_x(f_y)$. Which statement is correct?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("misread", "This reads the subscripts in the opposite order from the stated convention."),
            ("theorem", "This assumes the rational term contributes no mixed derivative because it vanishes on both axes."),
            ("theorem", "This copies the y-then-x result into both entries without checking continuity of the mixed partials."),
            ("theorem", "This copies the x-then-y result into both entries without checking continuity of the mixed partials.")]),
        solution=[rf"For $y\ne0$, $f_x(0,y)=\lim_{{h\to0}}\dfrac{{f(h,y)-f(0,y)}}{{h}}=\lim_{{h\to0}}\left({tex(a*y)}+{tex(k*y)}\dfrac{{h^2-y^2}}{{h^2+y^2}}\right)={tex((a-k)*y)}$, and $f_x(0,0)=0$.",
                  rf"Similarly, for $x\ne0$, $f_y(x,0)=\lim_{{h\to0}}\dfrac{{f(x,h)-f(x,0)}}{{h}}=\lim_{{h\to0}}\left({tex(a*x)}+{tex(k*x)}\dfrac{{x^2-h^2}}{{x^2+h^2}}\right)={tex((a+k)*x)}$, and $f_y(0,0)=0$.",
                  rf"Differentiating along the axes at $0$ gives $f_{{xy}}(0,0)={a-k}$ and $f_{{yx}}(0,0)={a+k}$.", options[0]],
        idea="Existence of mixed partials at a point alone does not justify interchanging their order.",
        hints=["Find the first partial on an entire coordinate axis using its definition.", "Then differentiate along that axis to obtain the mixed partial at the origin."],
        check=check)


@family("pd_partials.linear_approximation", ["linear-approx", "differentiability", "partials"], 2,
        "compute", 120, "Use the linear approximation")
def linear_approximation(rng):
    while True:
        a, n = rng.randint(2, 4), rng.randint(2, 4)
        p, q = rng.randint(-2, 2), rng.randint(-2, 2)
        b = n**2-p-a*q
        h, k = sp.Rational(nz(rng, -2, 2), 10), sp.Rational(nz(rng, -2, 2), 10)
        delta = h+a*k
        answer = n+delta/(2*n)
        wrong = [n+delta, delta/(2*n), n+(h+k)/(2*n), n+delta/n]
        if delta and n**2+delta > 0 and _distinct([answer, *wrong]):
            break
    f = sp.sqrt(x+a*y+b)
    # Restrict to the displacement line and use the defining first-order limit.
    on_line = f.subs({x: p+t*h, y: q+t*k})
    check = n+sp.limit((on_line-n)/t, t, 0)
    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on the open domain ${tex(x+a*y+b)}>0$. Using the linearization at $({p},{q})$, estimate $f\!\left({tex(p+h)},{tex(q+k)}\right)$. Give the linear estimate, not the exact function value.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("formula", "This treats the square root as having derivative one."),
            ("formula", "This gives only the predicted change and omits the base value."),
            ("formula", "This drops the coefficient of y from the y partial derivative."),
            ("formula", "This omits the factor of one half in the square-root derivative.")]),
        solution=[rf"Differentiating gives $f_x={tex(sp.diff(f, x))}$ and $f_y={tex(sp.diff(f, y))}$, so at $({p},{q})$, $f={n}$, $f_x={tex(sp.Rational(1, 2*n))}$, and $f_y={tex(sp.Rational(a, 2*n))}$.",
                  rf"Use $L=f+f_x\Delta x+f_y\Delta y$ with $(\Delta x,\Delta y)={tex(sp.Tuple(h,k))}$.",
                  rf"The linear estimate is ${tex(answer)}$."],
        idea="Differentiability means that the linear part predicts small changes to first order.",
        hints=["Identify the base value and the two coordinate increments.", "Multiply each increment by the corresponding partial at the base point."],
        check=check)


@family("pd_partials.axes_are_not_enough", ["differentiability"], 3,
        "counterexample", 120, "Partials do not guarantee continuity")
def axes_are_not_enough(rng):
    while True:
        a, b, k = [nz(rng, -3, 3) for _ in range(3)]
        off = a*x+b*y+k*x*y/(x**2+y**2)
        options = [
            "Both first partials exist, but the function is not continuous at the origin.",
            "Both first partials exist, and the function is differentiable at the origin.",
            "The function is continuous but not differentiable at the origin.",
            "Neither first partial exists, and the function is not continuous at the origin.",
            "Exactly one first partial exists, and the function is continuous at the origin."]
        if _distinct(options) and k:
            break

    def check():
        dx = sp.limit(off.subs({x: t, y: 0})/t, t, 0)
        dy = sp.limit(off.subs({x: 0, y: t})/t, t, 0)
        exists = [bool(v.is_finite) for v in (dx, dy)]
        diagonal = off.subs({x: t, y: t})
        continuous = bool(sp.limit(diagonal, t, 0) == 0)
        residual = sp.limit((diagonal-dx*t-dy*t)/(sp.sqrt(2)*t), t, 0, dir="+")
        differentiable = bool(continuous and residual == 0)
        return [all(exists) and not continuous, all(exists) and differentiable,
                continuous and not differentiable, not any(exists) and not continuous,
                sum(exists) == 1 and continuous]

    return Q(
        stem=rf"Define $f(0,0)=0$ and $f(x,y)={tex(off)}$ for every other point of $\mathbb R^2$. Which statement is correct?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("theorem", "This incorrectly concludes differentiability from the existence of the two partial derivatives."),
            ("concept", "This checks the axes but misses the nonzero limiting contribution on the diagonal."),
            ("concept", "This assumes discontinuity prevents coordinate partial derivatives from existing."),
            ("concept", "This mistakes the two linear axis restrictions for a failure of one partial derivative.")]),
        solution=[rf"On the axes, $f(x,0)={tex(a*x)}$ and $f(0,y)={tex(b*y)}$, so $f_x(0,0)={a}$ and $f_y(0,0)={b}$ both exist.",
                  rf"Along $x=y=t\ne0$, $f(t,t)={tex((a+b)*t+sp.Rational(k,2))}$, whose limit as $t\to0$ is ${tex(sp.Rational(k,2))}\ne0=f(0,0)$.",
                  options[0]],
        idea="Partial derivatives examine only coordinate directions; continuity must hold along every approach.",
        hints=["First restrict the function to each coordinate axis.", "Compare those limits with the limit on the line y = x."],
        check=check)


@family("pd_partials.continuous_partials", ["differentiability", "higher-partials"],
        4, "theorem-choice", 150, "Continuous first partials are sufficient")
def continuous_partials(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        c = rng.randint(1, 4)
        power = rng.choice([sp.Rational(3, 2), sp.Rational(4, 3), sp.Rational(5, 3)])
        f = a*x+b*y+c*sp.Abs(x)**power
        options = [
            r"$f$ is differentiable at the origin, but $f_{xx}(0,0)$ does not exist.",
            r"$f$ is differentiable at the origin, and $f_{xx}(0,0)$ exists.",
            r"$f$ is continuous but not differentiable at the origin.",
            r"$f_x(0,0)$ does not exist.",
            r"$f$ is not continuous at the origin."]
        if _distinct(options) and 1 < power < 2:
            break

    def check():
        u, radius = sp.symbols("u radius", positive=True)
        # Bound the remainder over the entire circle, not just selected paths:
        # |x| <= radius gives |R|/radius <= c*radius**(power-1).
        dx_plus = sp.limit((a*u+c*u**power)/u, u, 0, dir="+")
        dx_minus = sp.limit((-a*u+c*u**power)/(-u), u, 0, dir="+")
        first_exists = bool(dx_plus == dx_minus and dx_plus.is_finite)
        continuous_bound = (abs(a)+abs(b))*radius+c*radius**power
        continuous = bool(sp.limit(continuous_bound, radius, 0, dir="+") == 0)
        remainder_bound = c*radius**power/radius
        differentiable = bool(first_exists and sp.limit(remainder_bound, radius, 0, dir="+") == 0)
        right_second = sp.limit((sp.diff(a*u+c*u**power, u)-dx_plus)/u, u, 0, dir="+")
        second_exists = bool(right_second.is_finite)
        return [differentiable and not second_exists, differentiable and second_exists,
                continuous and not differentiable, not first_exists, not continuous]

    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. Which statement correctly describes its behavior at $(0,0)$? All derivatives mentioned must be finite real numbers.",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("theorem", "This assumes continuous first partials also guarantee second partial derivatives."),
            ("theorem", "This mistakes failure of a second derivative for failure of differentiability."),
            ("formula", "This ignores that the exponent greater than one makes the first difference quotient converge."),
            ("concept", "This mistakes the absolute-value power for a jump discontinuity.")]),
        solution=[rf"For $x\ne0$, $f_x={a}+{tex(c*power)}\operatorname{{sgn}}(x)|x|^{{{tex(power-1)}}}$; at $x=0$, $f_x={a}$. Also $f_y={b}$.",
                  "Both first partials are continuous near the origin, so the function is differentiable there.",
                  rf"For $x>0$, the difference quotient for $f_x(x,0)$ at $0$ is ${tex(c*power)}x^{{{tex(power-2)}}}$, which is unbounded as $x\to0^+$.",
                  options[0]],
        idea="Continuous first partials on a neighborhood guarantee differentiability, but do not guarantee second derivatives.",
        hints=["Find the first partial at zero using a difference quotient.", "Compare the exponent after one derivative with the exponent after two derivatives."],
        check=check)


@family("pd_partials.chain_table", ["chain-rule"], 2, "compute", 90,
        "Chain rule from local data")
def chain_table(rng):
    while True:
        p, q = rng.randint(-2, 2), rng.randint(-2, 2)
        a, b, u, v = [nz(rng, -3, 3) for _ in range(4)]
        answer = sp.Integer(a*u+b*v)
        wrong = [sp.Integer(a*u), sp.Integer(b*v), sp.Integer(a*v+b*u), sp.Integer(a*u-b*v)]
        if answer and _distinct([answer, *wrong]):
            break
    # An explicit nonlinear model realizes exactly the given first-order data.
    model = a*(x-p)+b*(y-q)+(x-p)**2*(y-q)
    composite = model.subs({x: p+u*t+t**2, y: q+v*t-t**2}, simultaneous=True)
    check = sp.diff(composite, t).subs(t, 0)
    return Q(
        stem=(rf"Suppose $f$ is continuously differentiable on an open neighborhood of $({p},{q})$, and $x(t),y(t)$ are differentiable for real $t$ near $0$. The local data are:"
              "\n\n| Quantity | Value |\n|---|---|\n"
              rf"| $x(0)$ | ${p}$ |" "\n" rf"| $y(0)$ | ${q}$ |" "\n"
              rf"| $x'(0)$ | ${u}$ |" "\n" rf"| $y'(0)$ | ${v}$ |" "\n"
              rf"| $f_x({p},{q})$ | ${a}$ |" "\n" rf"| $f_y({p},{q})$ | ${b}$ |" "\n\n"
              r"Find $\left.\dfrac{d}{dt}f(x(t),y(t))\right|_{t=0}$."),
        answer=answer,
        distractors=_wrong(wrong, [
            ("formula", "This keeps only the branch through x and omits the branch through y."),
            ("formula", "This keeps only the branch through y and omits the branch through x."),
            ("coordinates", "This pairs each partial derivative with the other coordinate's velocity."),
            ("sign", "This subtracts the y contribution instead of adding both signed contributions.")]),
        solution=[r"The chain rule gives $\dfrac{df}{dt}=f_xx'+f_yy'$.",
                  rf"At $t=0$, this is $({a})({u})+({b})({v})={tex(answer)}$."],
        idea="Pair each coordinate velocity with the partial derivative in the same coordinate, then add.",
        hints=["Draw the two dependency paths from t to f.", "All partial derivatives must be evaluated at the point reached when t is zero."],
        check=check)


@family("pd_partials.polar_chain", ["chain-rule"], 3, "substitution", 120,
        "Angular change with radius fixed")
def polar_chain(rng):
    while True:
        a, b, c = [nz(rng, -3, 3) for _ in range(3)]
        radius = rng.randint(2, 4)
        angle = rng.choice([sp.Integer(0), sp.pi/2, sp.pi, 3*sp.pi/2])
        f = a*x**2+b*x*y+c*y**2
        answer = sp.simplify(b*radius**2*sp.cos(2*angle))
        wrong = [-answer, answer/radius, 2*answer, sp.Integer(0)]
        if a != c and _distinct([answer, *wrong]):
            break
    theta = sp.Symbol("theta", real=True)
    angular = (c-a)*sp.sin(2*theta)+b*sp.cos(2*theta)
    composed = f.subs({x: radius*sp.cos(t), y: radius*sp.sin(t)}, simultaneous=True)
    check = sp.diff(sp.expand_trig(composed), t).subs(t, angle).simplify()
    return Q(
        stem=rf"Let $z=f(x,y)={tex(f)}$ on $\mathbb R^2$, with $x=r\cos\theta$, $y=r\sin\theta$, $r>0$, and $\theta$ in radians increasing counterclockwise. Find $\partial z/\partial\theta$ at $(r,\theta)=({radius},{tex(angle)})$, holding $r$ fixed.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("orientation", "This reverses the specified direction of increasing angle."),
            ("coordinates", "This uses the unit tangential direction and gives change per unit arc length instead of per radian."),
            ("formula", "This inserts an extra factor of two when differentiating the mixed term xy."),
            ("concept", "This treats a fixed radius as though both Cartesian coordinates were fixed.")]),
        solution=[rf"We have $f_x={tex(sp.diff(f, x))}$ and $f_y={tex(sp.diff(f, y))}$; at fixed $r$, $x_\theta=-r\sin\theta$ and $y_\theta=r\cos\theta$.",
                  rf"Substituting $x=r\cos\theta$, $y=r\sin\theta$ into $z_\theta=f_xx_\theta+f_yy_\theta$ gives $z_\theta=r^2\bigl({tex(angular)}\bigr)$.",
                  rf"At $(r,\theta)=({radius},{tex(angle)})$, $z_\theta={tex(answer)}$."],
        idea="An angular derivative uses the velocity around the circle, whose length is the radius.",
        hints=["Both x and y depend on the angle, even when the radius is fixed.", "At a coordinate axis, one Cartesian velocity vanishes; keep the other branch."],
        check=check)


@family("pd_partials.missing_chain_data", ["chain-rule"], 3, "missing-info", 90,
        "A missing branch cannot be inferred")
def missing_chain_data(rng):
    while True:
        p, q = rng.randint(-2, 2), rng.randint(-2, 2)
        a, u, v = [nz(rng, -3, 3) for _ in range(3)]
        guesses = [sp.Integer(a*u), sp.Integer(a*(u+v)), sp.Integer(a), sp.Integer(0)]
        if len(set(guesses)) == 4:
            options = [r"The value of $w'(0)$ is not determined by these data."] + [rf"The value of $w'(0)$ must be ${tex(g)}$." for g in guesses]
            if _distinct(options):
                break

    def check():
        # Each polynomial satisfies ALL given data. Distinct realized rates
        # disprove determination; test each proposed fixed value against them.
        rates = []
        for slope in (-2, -1, 0, 1, 2):
            witness = a*(x-p)+slope*(y-q)+(x-p)**2
            curve = witness.subs({x: p+u*t, y: q+v*t}, simultaneous=True)
            rates.append(sp.diff(curve, t).subs(t, 0))
        return [len(set(rates)) > 1] + [all(rate == g for rate in rates) for g in guesses]

    return Q(
        stem=rf"Let $w(t)=f(x(t),y(t))$. The function $f$ is continuously differentiable on an open neighborhood of $({p},{q})$, and $x,y$ are differentiable near $t=0$. You know $x(0)={p}$, $y(0)={q}$, $x'(0)={u}$, $y'(0)={v}$, and $f_x({p},{q})={a}$. No other data about $f$ are given. Which statement must be true?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("formula", "This ignores the unknown contribution through y."),
            ("concept", "This assumes the unknown y partial equals the given x partial."),
            ("concept", "This identifies the total derivative with the given x partial without accounting for the curve."),
            ("concept", "This assumes the composition is constant without any supporting data.")]),
        solution=[rf"The chain rule gives $w'(0)=({a})({u})+({v})f_y({p},{q})$.",
                  rf"The coefficient ${v}$ is nonzero, and the missing partial can vary independently of the given x partial.",
                  options[0]],
        idea="An unknown partial matters whenever its coordinate has nonzero velocity.",
        hints=["Write the complete chain rule before inserting the data.", "Can two smooth functions have the same x partial and different y partials?"],
        check=check)


@family("pd_partials.cylinder_rates", ["chain-rule"], 3, "multi-topic", 120,
        "Two changing dimensions of a cylinder")
def cylinder_rates(rng):
    while True:
        radius, height = rng.randint(2, 4), rng.randint(2, 5)
        u, v = rng.choice([1, 2]), -rng.choice([1, 2, 3])
        answer = sp.pi*(2*radius*height*u+radius**2*v)
        wrong = [sp.pi*radius**2*v, 2*sp.pi*radius*height*u,
                 sp.pi*(2*radius*u+radius**2*v), sp.pi*(2*radius*height*u-radius**2*v)]
        if answer != 0 and _distinct([answer, *wrong]):
            break
    # Extract the linear coefficient of the actual volume of an explicit motion.
    volume = sp.Poly(sp.pi*(radius+u*t)**2*(height+v*t), t)
    check = volume.coeff_monomial(t)
    return Q(
        stem=rf"A right circular cylinder has volume $V=\pi r^2h$, with $r,h>0$. Its radius and height are differentiable functions of time. At one instant, $r={radius}$ cm, $h={height}$ cm, $dr/dt={u}$ cm/s and $dh/dt={v}$ cm/s. Find the signed rate $dV/dt$ in $\mathrm{{cm}}^3/\mathrm{{s}}$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("formula", "This includes the changing height but omits the changing radius."),
            ("formula", "This includes the changing radius but omits the changing height."),
            ("formula", "This drops the height factor from the partial derivative with respect to radius."),
            ("sign", "This treats the decreasing height as increasing.")]),
        solution=[r"Use $\dfrac{dV}{dt}=2\pi rh\dfrac{dr}{dt}+\pi r^2\dfrac{dh}{dt}$.",
                  rf"Substitution gives $dV/dt={tex(answer)}\ \mathrm{{cm}}^3/\mathrm{{s}}$."],
        idea="For a quantity depending on several changing dimensions, every changing dimension contributes to its rate.",
        hints=["Find the two partial derivatives of the volume.", "Use the signed height rate, since the cylinder is shrinking vertically."],
        check=check)


@family("pd_partials.implicit_gradient", ["implicit-diff"], 3, "reverse", 150,
        "Partials on the upper ellipsoid")
def implicit_gradient(rng):
    while True:
        a, b = rng.randint(2, 4), rng.randint(2, 4)
        p, q, s = rng.randint(1, 3), rng.randint(1, 3), rng.randint(2, 4)
        constant = p**2+a*q**2+b*s**2
        answer = sp.Tuple(-sp.Rational(p, b*s), -sp.Rational(a*q, b*s))
        wrong = [sp.Tuple(-answer[0], -answer[1]),
                 sp.Tuple(1/answer[0], 1/answer[1]),
                 sp.Tuple(-sp.Rational(p, s), -sp.Rational(q, s)),
                 sp.Tuple(-sp.Rational(p, b), -sp.Rational(a*q, b))]
        if _distinct([answer, *wrong]):
            break
    explicit = sp.sqrt((constant-x**2-a*y**2)/b)
    check = sp.Tuple(sp.diff(explicit, x).subs({x: p, y: q}),
                     sp.diff(explicit, y).subs({x: p, y: q}))
    return Q(
        stem=rf"On the upper sheet $z>0$ of $x^2+{a}y^2+{b}z^2={constant}$, regard $z=z(x,y)$ on the open domain $x^2+{a}y^2<{constant}$. Find $(z_x,z_y)$ at $({p},{q},{s})$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("sign", "This loses the minus sign when moving the independent-variable term across the equation."),
            ("formula", "This inverts each ratio of partial derivatives."),
            ("formula", "This treats the ellipsoid as a sphere and discards its coefficients."),
            ("formula", "This omits the factor z when differentiating the squared dependent variable.")]),
        solution=[rf"Differentiate the defining equation: $2x+{2*b}zz_x=0$ and ${2*a}y+{2*b}zz_y=0$.",
                  rf"Hence $z_x=-x/({b}z)$ and $z_y=-{a}y/({b}z)$.",
                  rf"At the point, $(z_x,z_y)={tex(answer)}$."],
        idea="The dependent variable changes even when the other independent coordinate is held fixed.",
        hints=["When differentiating z squared, include the derivative of z.", "Solve each resulting equation for the requested partial derivative."],
        check=check)


@family("pd_partials.implicit_function_test", ["implicit-diff"], 2,
        "concept", 90, "Check the implicit function theorem hypotheses")
def implicit_function_test(rng):
    while True:
        p, q, s = [rng.randint(-3, 3) for _ in range(3)]
        radius = rng.randint(2, 5)
        F = (x-p)**2+(y-q)**2+(z-s)**2-radius**2
        points = [sp.Tuple(p, q, s+radius), sp.Tuple(p+radius, q, s),
                  sp.Tuple(p, q+radius, s), sp.Tuple(p, q, s+radius+1),
                  sp.Tuple(p+radius, q+radius, s+radius)]
        if _distinct(points):
            break
    options = [rf"$P={tex(point)}$" for point in points]

    def check():
        # Solve explicitly for z(x,y) and check whether a real branch passes
        # through P with finite real partial derivatives (independent of F_z != 0).
        branches = sp.solve(F, z)
        branch_data = [(br, sp.diff(br, x), sp.diff(br, y)) for br in branches]
        flags = []
        for point in points:
            at = {x: point[0], y: point[1]}
            ok = False
            for br, bx, by in branch_data:
                val = sp.simplify(br.subs(at))
                if val.is_real and sp.simplify(val - point[2]) == 0:
                    dx, dy = bx.subs(at), by.subs(at)
                    if dx.is_real and dx.is_finite and dy.is_real and dy.is_finite:
                        ok = True
                        break
            flags.append(ok)
        return flags

    return Q(
        stem=rf"Let $F(x,y,z)={tex(F)}$ on $\mathbb R^3$. At which listed point $P$ do the hypotheses of the implicit function theorem certify that the level set $F=0$ is locally the graph of a continuously differentiable function $z=z(x,y)$ through $P$?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("coordinates", "This checks a nonzero x partial even though z is the proposed dependent variable."),
            ("coordinates", "This checks a nonzero y partial even though z is the proposed dependent variable."),
            ("theorem", "This checks the z partial but forgets that the point must lie on the specified level set."),
            ("theorem", "This assumes nonzero partials suffice without checking the level-set equation.")]),
        solution=[r"Since $F$ is a polynomial, its first partials are continuous everywhere; the remaining tests are $F(P)=0$ and $F_z(P)\ne0$.",
                  rf"Here $F_z={tex(2*(z-s))}$. Only ${tex(points[0])}$ passes both tests, with $F_z={2*radius}$.",
                  options[0]],
        idea="To solve a level-set equation for a dependent variable locally, check its partial derivative and membership in the level set.",
        hints=["First discard points that do not satisfy the equation.", "Which partial corresponds to the variable you want to solve for?"],
        check=check)


@family("pd_partials.implicit_second", ["implicit-diff", "higher-partials", "chain-rule"],
        5, "unfamiliar", 240, "A mixed derivative of an implicit surface")
def implicit_second(rng):
    while True:
        p, q, s = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)
        constant = p*s+q*s**2
        D = sp.Integer(p+2*q*s)
        zx, zy = -s/D, -s**2/D
        answer = sp.factor(-(zy+2*s*zx+2*q*zx*zy)/D)
        wrong = [sp.Integer(0), 3*s**2/D**2,
                 -(2*s*zx+2*q*zx*zy)/D, -answer]
        if answer and _distinct([answer, *wrong]):
            break

    def check():
        # Solve the quadratic first, then numerically differentiate that branch.
        # No implicit derivative or solution formula is used in this check.
        with mp.workdps(50):
            def root(u, v):
                return (-u+mp.sqrt(u*u+4*constant*v))/(2*v)
            observed = mp.diff(root, (mp.mpf(p), mp.mpf(q)), (1, 1))
            return sp.Float(str(observed), 45)

    return Q(
        stem=rf"For $x>0$ and $y>0$, let $z=z(x,y)>0$ be the positive solution of $xz+yz^2={constant}$. This branch is smooth since $x+2yz>0$. Find $z_{{xy}}=\partial_y(z_x)$ at $(x,y,z)=({p},{q},{s})$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("concept", "This treats z as independent of x and y and concludes there is no mixed contribution."),
            ("formula", "This omits the term involving the product of the two first partial derivatives."),
            ("formula", "This fails to differentiate the standalone z term in the first differentiated equation."),
            ("sign", "This loses the minus sign when solving the differentiated constraint for the mixed partial.")]),
        solution=[r"First, $z+(x+2yz)z_x=0$ and $z^2+(x+2yz)z_y=0$.",
                  rf"At the point, $x+2yz={tex(D)}$, $z_x={tex(zx)}$, and $z_y={tex(zy)}$.",
                  r"Differentiate the first equation in $y$: $z_y+(2z+2yz_y)z_x+(x+2yz)z_{xy}=0$.",
                  rf"Solving at the point gives $z_{{xy}}={tex(answer)}$."],
        idea="A second implicit derivative must differentiate both the coefficients and the first derivative of the dependent variable.",
        hints=["Find both first partial derivatives from the constraint.", "Differentiate the equation for the x partial with respect to y, using the product rule."],
        check=check)
