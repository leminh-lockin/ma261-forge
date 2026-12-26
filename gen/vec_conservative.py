"""Question families for conservative vector fields, potentials, and FTLI (Briggs 3e, 17.3)."""
import re
import mpmath
import sympy as sp
from gen.core import Q, family, nz, tex, vec

X, Y, Z, T, U, V, W = sp.symbols("x y z t u v w", real=True)


def _mp(val):
    return mpmath.mpf(str(sp.N(val, 20)))


def _num_line_2d(F, r_expr, a, b):
    """Numerically integrate F(r(t)) . r'(t) dt from a to b using mpmath."""
    dr = [sp.diff(c, T) for c in r_expr]
    sub = {X: r_expr[0], Y: r_expr[1]}
    integrand = F[0].subs(sub) * dr[0] + F[1].subs(sub) * dr[1]
    fn = sp.lambdify(T, integrand, "mpmath")
    return mpmath.quad(fn, [_mp(a), _mp(b)])


def _num_line_3d(F, r_expr, a, b):
    """Numerically integrate F(r(t)) . r'(t) dt in R^3 from a to b using mpmath."""
    dr = [sp.diff(c, T) for c in r_expr]
    sub = {X: r_expr[0], Y: r_expr[1], Z: r_expr[2]}
    integrand = sum(F[i].subs(sub) * dr[i] for i in range(3))
    fn = sp.lambdify(T, integrand, "mpmath")
    return mpmath.quad(fn, [_mp(a), _mp(b)])


def _expr_distinct(opts):
    """Fast distinctness check for numbers, symbolic expressions, or sp.Tuple options."""
    pts = [
        {X: sp.Rational(137, 100), Y: sp.Rational(211, 100), Z: sp.Rational(173, 100)},
        {X: sp.Rational(241, 100), Y: sp.Rational(73, 100), Z: sp.Rational(119, 100)},
    ]

    def eval_opt(o, pt):
        if isinstance(o, sp.Tuple):
            return tuple(complex(sp.N(sp.sympify(c).subs(pt), 20)).real for c in o)
        return (complex(sp.N(sp.sympify(o).subs(pt), 20)).real,)

    sigs = [[eval_opt(o, pt) for pt in pts] for o in opts]
    for i in range(len(opts)):
        for j in range(i):
            same_all = True
            for p_idx in range(len(pts)):
                for a_val, b_val in zip(sigs[i][p_idx], sigs[j][p_idx]):
                    if abs(a_val - b_val) > 1e-6 * max(1.0, abs(a_val), abs(b_val)):
                        same_all = False
                        break
                if not same_all:
                    break
            if same_all:
                return False
    return True


def _str_distinct(opts):
    return len({re.sub(r"\s+", "", s) for s in opts}) == len(opts)


def _signed_frac(k, denom_tex):
    sign = "-" if k < 0 else ""
    return rf"{sign}\frac{{{abs(k)}}}{{{denom_tex}}}"


def _coef(k):
    """Coefficient printed in front of a factor: 1 is dropped and -1 becomes a bare minus sign."""
    return {1: "", -1: "-"}.get(k, tex(k))


# ---------------------------------------------------------------------------
# 1. Conservative test (Level 1, reverse, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.find_param_2d", ["conservative-test", "higher-partials"], 1, "reverse", 75,
        "Parameter making a plane field conservative")
def find_param_2d(rng):
    k = sp.Symbol("k", real=True)
    while True:
        case = rng.randrange(3)
        c = nz(rng, -4, 4)
        d = nz(rng, -4, 4)
        if case == 0:
            p, q = rng.choice([(1, 3), (2, 2), (2, 4), (3, 2)])
            m_val = nz(rng, -3, 3)
            a = m_val * (p + 1) if p != 3 else 2 * m_val
            b = nz(rng, -4, 4)
            f_sym = a * X**p * Y**q + b * Y + c * X
            g_sym = k * X**(p + 1) * Y**(q - 1) + b * X + d * Y**2
            ans = sp.Rational(a * q, p + 1)
            wrong = [
                (-ans, "sign", "The sign of $k$ was reversed when equating $f_y$ and $g_x$."),
                (sp.Rational(a * (p + 1), q), "algebra", "The differentiation factors from $f_y$ and $g_x$ were inverted."),
                (sp.Integer(a), "formula", "The coefficients were matched without taking partial derivatives first."),
                (sp.Rational(a * p, q - 1), "concept", "This comes from matching $f_x$ with $g_y$ instead of $f_y$ with $g_x$."),
            ]
            step_partials = rf"Compute the cross partials: $f_y = {tex(sp.diff(f_sym, Y))}$ and $g_x = {tex(sp.diff(g_sym, X))}$."
            step_eq = rf"Setting $f_y = g_x$ gives ${a * q} = {p + 1}k$, so $k = {tex(ans)}$."
        elif case == 1:
            m_val, n_val = rng.choice([(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)])
            s = nz(rng, -3, 3)
            a = s * n_val
            f_sym = k * sp.exp(m_val * X) * sp.sin(n_val * Y) + c * X
            g_sym = a * sp.exp(m_val * X) * sp.cos(n_val * Y) + d * Y
            ans = sp.Rational(a * m_val, n_val)
            wrong = [
                (-ans, "sign", "The sign of $k$ was reversed when setting $f_y = g_x$."),
                (sp.Rational(a * n_val, m_val), "algebra", rf"The chain-rule factors ${m_val}$ and ${n_val}$ were swapped."),
                (sp.Integer(a), "formula", "The chain-rule factors from differentiating the exponential and sine were omitted."),
                (-sp.Rational(a * n_val, m_val), "concept", "This matches $f_x$ with $g_y$ instead of using $f_y = g_x$."),
            ]
            step_partials = rf"Compute the cross partials: $f_y = {tex(sp.diff(f_sym, Y))}$ and $g_x = {tex(sp.diff(g_sym, X))}$."
            step_eq = rf"Setting $f_y = g_x$ gives ${_coef(n_val)}k = {a * m_val}$, so $k = {tex(ans)}$."
        else:
            m_val, n_val = rng.choice([(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)])
            s = nz(rng, -3, 3)
            a = s * m_val
            f_sym = a * sp.cos(m_val * X) * sp.cos(n_val * Y) + c * X
            g_sym = k * sp.sin(m_val * X) * sp.sin(n_val * Y) + d * Y
            ans = sp.Rational(-a * n_val, m_val)
            wrong = [
                (-ans, "sign", "The minus sign from differentiating $\\cos$ in $f_y$ was dropped."),
                (sp.Rational(-a * m_val, n_val), "algebra", "The chain-rule factors from differentiating in $x$ and $y$ were inverted."),
                (sp.Integer(a), "formula", "The coefficients were set equal without computing partial derivatives."),
                (sp.Integer(-a), "formula", "The minus sign was kept, but the chain-rule factors were dropped."),
            ]
            step_partials = rf"Compute the cross partials: $f_y = {tex(sp.diff(f_sym, Y))}$ and $g_x = {tex(sp.diff(g_sym, X))}$."
            step_eq = rf"Setting $f_y = g_x$ gives ${-a * n_val} = {_coef(m_val)}k$, so $k = {tex(ans)}$."

        opts = [ans, *[w[0] for w in wrong]]
        if not _expr_distinct(opts):
            continue

        # Independent check: circulation around a small circle where F = F0 + k*F1 has I0 + k*I1 = 0
        F0 = [f_sym.subs(k, 0), g_sym.subs(k, 0)]
        F1 = [sp.diff(f_sym, k), sp.diff(g_sym, k)]
        loop = [sp.Rational(1, 4) + sp.Rational(3, 20) * sp.cos(T),
                sp.Rational(1, 4) + sp.Rational(3, 20) * sp.sin(T)]
        i0 = _num_line_2d(F0, loop, 0, 2 * sp.pi)
        i1 = _num_line_2d(F1, loop, 0, 2 * sp.pi)
        if abs(i1) > 1e-4:
            chk = float(-i0 / i1)
            break

    return Q(
        stem=rf"Find the constant $k$ for which the vector field $\mathbf F(x,y) = {vec([f_sym, g_sym])}$ is conservative on $\mathbb R^2$.",
        answer=ans,
        distractors=wrong,
        solution=[
            r"Because $\mathbf F = \langle f, g \rangle$ is defined on the simply connected domain $\mathbb R^2$, it is conservative exactly when $f_y = g_x$.",
            step_partials,
            step_eq,
        ],
        idea=r"On a simply connected plane domain like $\mathbb R^2$, a smooth field $\langle f, g \rangle$ is conservative if and only if $f_y = g_x$.",
        hints=[
            r"Since the domain is all of $\mathbb R^2$, apply the cross-partials test $f_y = g_x$.",
            r"Differentiate the first component with respect to $y$ and the second component with respect to $x$, then compare coefficients.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 2. Conservative test (Level 1, concept, conceptual)
# ---------------------------------------------------------------------------
@family("vec_conservative.test_field_choice", ["conservative-test", "vector-fields"], 1, "concept", 75,
        "Choosing the second component of a conservative plane field")
def test_field_choice(rng):
    loop1 = [sp.Rational(1, 4) + sp.Rational(3, 20) * sp.cos(T),
             sp.Rational(1, 4) + sp.Rational(3, 20) * sp.sin(T)]
    loop2 = [sp.Rational(3, 5) + sp.Rational(3, 20) * sp.cos(T),
             sp.Rational(3, 10) + sp.Rational(3, 20) * sp.sin(T)]

    while True:
        style = rng.randrange(2)
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -3, 3)
        if style == 0:
            f_expr = 2 * a * X * Y + b * Y**2 + 2 * c * X
            g_ok = a * X**2 + 2 * b * X * Y + 2 * d * Y
            g_list = [
                g_ok,
                -a * X**2 + 2 * b * X * Y + 2 * d * Y,
                a * Y**2 + 2 * c * Y + b * X,
                2 * a * X**2 + b * X * Y + 2 * d * Y,
                a * X**2 + 2 * b * X * Y + 2 * c * X,
            ]
            reasons = [
                ("sign", "The sign on the $x^2$ term makes $g_x$ disagree with $f_y$."),
                ("formula", "This choice satisfies $g_y = f_x$ instead of the conservative test $g_x = f_y$."),
                ("algebra", rf"The factor $2$ was put on the $x^2$ term instead of the $xy$ term, so $g_x = {tex(sp.diff(g_list[3], X))}$ does not equal $f_y$."),
                ("concept", rf"The term ${tex(2 * c * X)}$ was copied from $f$. It vanishes in $f_y$ but adds the constant ${2 * c}$ to $g_x$."),
            ]
        else:
            m_val, n_val = rng.choice([(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)])
            f_expr = a * m_val * sp.exp(m_val * X) * sp.sin(n_val * Y) + b * Y + 2 * c * X
            g_ok = a * n_val * sp.exp(m_val * X) * sp.cos(n_val * Y) + b * X + 2 * d * Y
            g_list = [
                g_ok,
                -a * n_val * sp.exp(m_val * X) * sp.cos(n_val * Y) + b * X + 2 * d * Y,
                a * m_val * sp.exp(m_val * X) * sp.cos(n_val * Y) + b * X + 2 * d * Y,
                a * n_val * sp.exp(m_val * X) * sp.cos(n_val * Y) - b * X + 2 * d * Y,
                a * m_val * sp.exp(m_val * X) * sp.sin(n_val * Y) + b * X + 2 * d * Y,
            ]
            reasons = [
                ("sign", "The sign of the exponential term was reversed, so that term of $g_x$ is the negative of the one in $f_y$."),
                ("algebra", rf"The chain-rule factors in $x$ and $y$ were mixed up: the exponential term of $g_x$ has coefficient ${a * m_val**2}$, but in $f_y$ it is ${a * m_val * n_val}$."),
                ("sign", rf"The sign of the linear term was reversed, so $g_x$ contains the constant ${-b}$ where $f_y$ has ${b}$."),
                ("formula", rf"The exponential term was copied from $f$, but differentiating $\sin({_coef(n_val)}y)$ with respect to $y$ produces a cosine, so $f_y$ has no sine term."),
            ]

        opts = [rf"$g(x,y) = {tex(g)}$" for g in g_list]
        if not _str_distinct(opts):
            continue

        def make_check(f_c, gs):
            def check():
                res = []
                for g_c in gs:
                    i1 = _num_line_2d([f_c, g_c], loop1, 0, 2 * sp.pi)
                    i2 = _num_line_2d([f_c, g_c], loop2, 0, 2 * sp.pi)
                    res.append(abs(i1) < 1e-6 and abs(i2) < 1e-6)
                return res
            return check

        chk = make_check(f_expr, g_list)
        if chk() == [True, False, False, False, False]:
            break

    fy = sp.diff(f_expr, Y)
    return Q(
        stem=rf"A smooth vector field $\mathbf F(x,y) = \langle f(x,y), g(x,y) \rangle$ on $\mathbb R^2$ has first component $f(x,y) = {tex(f_expr)}$. Which choice of $g(x,y)$ makes $\mathbf F$ conservative on $\mathbb R^2$?",
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            rf"On $\mathbb R^2$, $\mathbf F$ is conservative exactly when $g_x = f_y$. Here $f_y = {tex(fy)}$.",
            rf"Differentiating each option with respect to $x$, only $g(x,y) = {tex(g_ok)}$ gives $g_x = {tex(sp.diff(g_ok, X))} = f_y$.",
            rf"Therefore the correct choice is {opts[0]}.",
        ],
        idea=r"For a smooth plane field on $\mathbb R^2$, matching $g_x = f_y$ is both necessary and sufficient for being conservative.",
        hints=[
            r"Compute $f_y$ first; any pure $x$-terms in $f$ disappear.",
            r"Differentiate each candidate $g(x,y)$ with respect to $x$ and check which one equals $f_y$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 3. Potentials (Level 2, compute, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.potential_2d", ["potentials", "conservative-test"], 2, "compute", 90,
        "Finding a 2D potential function")
def potential_2d(rng):
    while True:
        case = rng.randrange(3)
        a = nz(rng, -3, 3)
        c = nz(rng, -4, 4)
        d = nz(rng, -4, 4)
        c0 = nz(rng, -5, 5)
        u_term = c * X**2
        v_term = d * Y**rng.choice([2, 3])
        if case == 0:
            b = nz(rng, -3, 3)
            m_term = a * X**2 * Y + b * X * Y**2
        elif case == 1:
            m_val = nz(rng, -2, 2)
            m_term = a * X * sp.exp(m_val * Y) if rng.randrange(2) == 0 else a * Y * sp.exp(m_val * X)
        else:
            m_val = rng.choice([1, 2, 3])
            m_term = a * Y * sp.sin(m_val * X) if rng.randrange(2) == 0 else a * X * sp.cos(m_val * Y)

        phi = m_term + u_term + v_term + c0
        f_expr = sp.diff(phi, X)
        g_expr = sp.diff(phi, Y)

        wrong = [
            (2 * m_term + u_term + v_term + c0, "concept",
             "Adding $\\int f\\,dx$ and $\\int g\\,dy$ directly counts the shared mixed terms twice."),
            (m_term + u_term + c0, "formula",
             "Integrating only $f$ with respect to $x$ leaves out the pure $y$-term $h(y)$."),
            (m_term + u_term - v_term + c0, "sign",
             "The sign of the pure $y$-term $h(y)$ was reversed when matching $\\varphi_y = g$."),
            (m_term + u_term + v_term, "misread",
             "The initial condition for $\\varphi(0,0)$ was ignored and the constant was taken as $0$."),
        ]
        if _expr_distinct([phi, *[w[0] for w in wrong]]):
            break

    # Independent check: FTLI along the two-segment path (0,0) -> (x,0) -> (x,y)
    phi_chk = (c0
               + sp.integrate(f_expr.subs({X: U, Y: 0}), (U, 0, X))
               + sp.integrate(g_expr.subs({Y: V}), (V, 0, Y)))
    part_x = m_term + u_term
    return Q(
        stem=rf"The vector field $\mathbf F(x,y) = {vec([f_expr, g_expr])}$ is conservative on $\mathbb R^2$. Find the potential function $\varphi(x,y)$ satisfying $\varphi(0,0) = {c0}$.",
        answer=phi,
        distractors=wrong,
        solution=[
            rf"Integrate $\varphi_x = f$ with respect to $x$: $\varphi(x,y) = {tex(part_x)} + h(y)$.",
            rf"Differentiate with respect to $y$ and set equal to $g$: ${tex(sp.diff(part_x, Y))} + h'(y) = {tex(g_expr)}$, so $h'(y) = {tex(sp.diff(v_term, Y))}$ and $h(y) = {tex(v_term)} + C$.",
            rf"Using $\varphi(0,0) = {c0}$ gives $C = {c0}$, so $\varphi(x,y) = {tex(phi)}$.",
        ],
        idea=r"Integrate one component with respect to its variable, include an unknown function of the other variable, and match the second partial derivative.",
        hints=[
            r"Start by integrating the first component with respect to $x$, adding an arbitrary function $h(y)$.",
            r"Differentiate your expression with respect to $y$ and compare it with $g(x,y)$ to find $h'(y)$.",
            r"Use the given value $\varphi(0,0)$ at the end to fix the constant.",
        ],
        check=phi_chk,
    )


# ---------------------------------------------------------------------------
# 4. Potentials (Level 2, find-error, conceptual)
# ---------------------------------------------------------------------------
@family("vec_conservative.potential_find_error", ["potentials", "conservative-test"], 2, "find-error", 90,
        "Diagnosing an error when finding a potential function")
def potential_find_error(rng):
    while True:
        scen = rng.randrange(2)
        a = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -3, 3)
        m_choice = rng.randrange(4)
        if m_choice == 0:
            m_term = a * X**2 * Y
        elif m_choice == 1:
            m_term = a * X * Y**2
        elif m_choice == 2:
            m_val = rng.choice([1, 2])
            m_term = a * X * sp.exp(m_val * Y)
        else:
            m_val = rng.choice([1, 2])
            m_term = a * Y * sp.sin(m_val * X)

        u_term = c * X**2
        v_term = d * Y**rng.choice([2, 3])
        phi = m_term + u_term + v_term
        f_expr = sp.diff(phi, X)
        g_expr = sp.diff(phi, Y)

        if scen == 0:
            psi = 2 * m_term + u_term + v_term
            stem = (
                rf"A student looks for a potential function of $\mathbf F(x,y) = {vec([f_expr, g_expr])}$ on $\mathbb R^2$:"
                rf" Step 1: $\int f\,dx = {tex(m_term + u_term)} + h(y)$."
                rf" Step 2: $\int g\,dy = {tex(m_term + v_term)} + k(x)$."
                rf" Step 3: Adding both antiderivatives gives $\psi(x,y) = {tex(psi)}$."
                r" Which statement correctly evaluates the student's work?"
            )
            cands = [phi, psi, None, u_term - v_term, m_term]
            opts = [
                rf"Step 3 double-counts ${tex(m_term)}$; a valid potential is $\varphi(x,y) = {tex(phi)}$.",
                rf"The work is correct; $\psi(x,y) = {tex(psi)}$ satisfies $\nabla\psi = \mathbf F$.",
                r"The field $\mathbf F$ is not conservative on $\mathbb R^2$, so no potential function exists.",
                rf"Step 3 should subtract the two integrals instead, giving $\varphi(x,y) = {tex(u_term - v_term)}$.",
                rf"Step 3 should keep only the shared term, giving $\varphi(x,y) = {tex(m_term)}$.",
            ]
            reasons = [
                ("concept", "Adding both partial integrals doubles every term that depends on both $x$ and $y$."),
                ("theorem", "Here $f_y = g_x$ on $\\mathbb R^2$, so $\\mathbf F$ is conservative and has a potential."),
                ("formula", "Subtracting the integrals cancels the shared term and flips the sign of the $y$-term."),
                ("algebra", "Keeping only the shared term drops the pure $x$- and $y$-terms needed for $\\nabla\\varphi = \\mathbf F$."),
            ]
            sol = [
                rf"Check $\nabla\psi$: $\psi_x = {tex(sp.diff(psi, X))} \ne f$ because ${tex(m_term)}$ was counted in both partial integrals.",
                rf"Each shared term should appear only once alongside the single-variable terms ${tex(u_term)}$ and ${tex(v_term)}$.",
                opts[0],
            ]
            wrong_psi = psi
        else:
            psi = m_term + u_term
            stem = (
                rf"A student looks for a potential function of $\mathbf F(x,y) = {vec([f_expr, g_expr])}$ on $\mathbb R^2$:"
                rf" Step 1: $\varphi(x,y) = \int f\,dx = {tex(psi)} + C$, where $C$ is a constant."
                rf" Step 2: Setting $C = 0$ gives $\psi(x,y) = {tex(psi)}$."
                r" Which statement correctly evaluates the student's work?"
            )
            cands = [phi, psi, None, m_term + u_term - v_term, 2 * m_term + u_term + v_term]
            opts = [
                rf"In Step 1 the integration constant can depend on $y$; matching $\varphi_y = g$ gives $\varphi(x,y) = {tex(phi)}$.",
                rf"The work is correct; $\psi(x,y) = {tex(psi)}$ satisfies $\nabla\psi = \mathbf F$.",
                r"The field $\mathbf F$ is not conservative on $\mathbb R^2$, so no potential function exists.",
                rf"Matching $\varphi_y = g$ requires subtracting the $y$-term, giving $\varphi(x,y) = {tex(m_term + u_term - v_term)}$.",
                rf"Step 2 should add $\int g\,dy$ to $\psi$, giving $\varphi(x,y) = {tex(2 * m_term + u_term + v_term)}$.",
            ]
            reasons = [
                ("concept", "Integrating only with respect to $x$ misses any term that depends purely on $y$."),
                ("theorem", "Here $f_y = g_x$ on $\\mathbb R^2$, so a potential function does exist."),
                ("sign", "Subtracting the $y$-term gives the wrong sign in $\\varphi_y$."),
                ("formula", "Adding $\\int g\\,dy$ to $\\psi$ double-counts the mixed term."),
            ]
            sol = [
                rf"Check $\psi_y = {tex(sp.diff(psi, Y))}$, which is missing ${tex(sp.diff(v_term, Y))}$ from $g(x,y)$.",
                rf"Replacing the constant $C$ with $h(y)$ gives $h'(y) = {tex(sp.diff(v_term, Y))}$, so $h(y) = {tex(v_term)} + C_0$.",
                opts[0],
            ]
            wrong_psi = psi

        if not _str_distinct(opts):
            continue

        def make_check(f_c, g_c, psi_c, cand_list):
            def is_pot(expr):
                return (sp.simplify(sp.diff(expr, X) - f_c) == 0
                        and sp.simplify(sp.diff(expr, Y) - g_c) == 0)

            def check():
                cons = sp.simplify(sp.diff(f_c, Y) - sp.diff(g_c, X)) == 0
                return [
                    (not is_pot(psi_c)) and is_pot(cand_list[0]),
                    is_pot(cand_list[1]),
                    not cons,
                    is_pot(cand_list[3]),
                    is_pot(cand_list[4]),
                ]
            return check

        chk = make_check(f_expr, g_expr, wrong_psi, cands)
        if chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=r"Always check a candidate potential by taking its gradient: shared terms appear once, and pure $y$-terms come from the unknown function $h(y)$.",
        hints=[
            r"Test the student's function $\psi$ directly by computing $\nabla\psi$ and comparing it with $\mathbf F$.",
            r"Notice which terms in $\nabla\psi$ have the wrong coefficient or are missing.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 5. FTLI (Level 2, compute, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.ftli_ugly_path_2d", ["ftli", "potentials", "work-integrals"], 2, "compute", 105,
        "Line integral of a conservative field along a messy 2D curve")
def ftli_ugly_path_2d(rng):
    while True:
        case = rng.randrange(3)
        a = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -3, 3)
        if case == 0:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            x1, y1 = rng.randint(-2, 3), rng.randint(-2, 3)
            b = nz(rng, -3, 3)
            m_term = a * X**2 * Y + b * X * Y
            u_term = c * X**2
            v_term = d * Y**2
        elif case == 1:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            x1, y1 = rng.randint(-2, 3), rng.randint(-2, 3)
            m_term = a * Y * sp.cos(sp.pi * X)
            u_term = c * X**2
            v_term = d * Y
        else:
            x0 = nz(rng, -2, 2)
            x1 = nz(rng, -2, 2)
            y0, y1 = rng.choice([(0, 1), (1, 0)])
            m_term = a * X * sp.exp(Y)
            u_term = c * X**2
            v_term = d * Y**2

        if (x0, y0) == (x1, y1):
            continue

        phi = m_term + u_term + v_term
        f_expr = sp.diff(phi, X)
        g_expr = sp.diff(phi, Y)

        subA = {X: x0, Y: y0}
        subB = {X: x1, Y: y1}
        phiA = sp.simplify(phi.subs(subA))
        phiB = sp.simplify(phi.subs(subB))
        ans = sp.simplify(phiB - phiA)
        if ans == 0 or phiA == 0:
            continue

        psi = 2 * m_term + u_term + v_term
        d_double = sp.simplify(psi.subs(subB) - psi.subs(subA))
        wrong = [
            (sp.simplify(phiA - phiB), "orientation", "The endpoints were subtracted in reverse order, giving $\\varphi(A) - \\varphi(B)$."),
            (phiB, "formula", "Only $\\varphi(B)$ was evaluated, forgetting to subtract $\\varphi(A)$."),
            (sp.simplify(phiB + phiA), "sign", "The endpoint values $\\varphi(B)$ and $\\varphi(A)$ were added instead of subtracted."),
            (d_double, "concept", "Shared terms were counted twice in the potential function before evaluating at the endpoints."),
        ]
        if not _expr_distinct([ans, *[w[0] for w in wrong]]):
            continue

        w1 = nz(rng, -2, 2)
        w2 = nz(rng, -2, 2)
        wig_choice = rng.randrange(3)
        if wig_choice == 0:
            rx = x0 + (x1 - x0) * T + w1 * sp.sin(sp.pi * T)
            ry = y0 + (y1 - y0) * T**2 + w2 * T * (1 - T)
        elif wig_choice == 1:
            rx = x0 + (x1 - x0) * T**2 + w1 * (T**3 - T)
            ry = y0 + (y1 - y0) * T + w2 * sp.sin(2 * sp.pi * T)
        else:
            rx = x0 + (x1 - x0) * T + w1 * T**2 * (1 - T)
            ry = y0 + (y1 - y0) * T + w2 * sp.sin(sp.pi * T)
        break

    # Independent check: direct numerical line integral along the messy curve r(t)
    chk = float(_num_line_2d([f_expr, g_expr], [rx, ry], 0, 1))
    return Q(
        stem=(
            rf"Evaluate $\int_C \mathbf F \cdot d\mathbf r$, where $\mathbf F(x,y) = {vec([f_expr, g_expr])}$"
            rf" and $C$ is parametrized by $\mathbf r(t) = {vec([rx, ry])}$ for $0 \le t \le 1$."
        ),
        answer=ans,
        distractors=wrong,
        solution=[
            rf"Check $f_y = {tex(sp.diff(f_expr, Y))} = g_x$ on $\mathbb R^2$, so $\mathbf F$ is conservative.",
            rf"Integrating $f$ with respect to $x$ gives $\varphi(x,y) = {tex(m_term + u_term)} + h(y)$. Matching $\varphi_y = g$ gives $h'(y) = {tex(sp.diff(v_term, Y))}$, so a potential is $\varphi(x,y) = {tex(phi)}$.",
            rf"The endpoints of $C$ are $A = \mathbf r(0) = ({x0}, {y0})$ and $B = \mathbf r(1) = ({x1}, {y1})$.",
            rf"By the Fundamental Theorem of Line Integrals, $\int_C \mathbf F \cdot d\mathbf r = \varphi(B) - \varphi(A) = ({tex(phiB)}) - ({tex(phiA)}) = {tex(ans)}$.",
        ],
        idea=r"When a field is conservative on a domain containing the curve, only the endpoints matter: find a potential $\varphi$ and compute $\varphi(B) - \varphi(A)$.",
        hints=[
            r"Do not plug $\mathbf r(t)$ into $\mathbf F$ right away; test whether $\mathbf F$ is conservative first.",
            r"Find a potential function $\varphi(x,y)$ and evaluate $\mathbf r(0)$ and $\mathbf r(1)$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 6. FTLI (Level 2, equivalent, conceptual)
# ---------------------------------------------------------------------------
@family("vec_conservative.ftli_path_equiv", ["ftli", "work-integrals"], 2, "equivalent", 75,
        "Curves giving the same conservative line integral")
def ftli_path_equiv(rng):
    test_phis = [X**2 + Y, X * Y + Y**2, X + Y**3]
    test_Fs = [[sp.diff(p, X), sp.diff(p, Y)] for p in test_phis]

    while True:
        x0, y0 = nz(rng, -3, 3), nz(rng, -3, 3)
        x1, y1 = nz(rng, -3, 3), nz(rng, -3, 3)
        if x0 == x1 or y0 == y1 or (x0, y0) == (-x1, -y1):
            continue
        k1 = nz(rng, -2, 2)
        sx, sy = nz(rng, -2, 2), nz(rng, -2, 2)

        r_C0 = [x0 + (x1 - x0) * T, y0 + (y1 - y0) * T]
        r_ok = [x0 + (x1 - x0) * T**2, y0 + (y1 - y0) * T + k1 * sp.sin(sp.pi * T)]
        r_rev = [x1 + (x0 - x1) * T, y1 + (y0 - y1) * T + k1 * T * (1 - T)]
        r_loop = [x0 + (x1 - x0) * sp.sin(sp.pi * T), y0 + (y1 - y0) * sp.sin(sp.pi * T)]
        r_shift = [x0 + sx + (x1 - x0) * T, y0 + sy + (y1 - y0) * T]
        r_wrong_end = [x0 + (x1 - x0) * T, y0 - (y1 - y0) * T]

        curves = [r_ok, r_rev, r_loop, r_shift, r_wrong_end]
        opts = [rf"$\mathbf r(t) = {vec(r)}$, $0 \le t \le 1$" for r in curves]
        if not _str_distinct(opts):
            continue

        def make_check(r0_c, c_list):
            def check():
                ref = [_num_line_2d(F_t, r0_c, 0, 1) for F_t in test_Fs]
                out = []
                for c_r in c_list:
                    vals = [_num_line_2d(F_t, c_r, 0, 1) for F_t in test_Fs]
                    out.append(all(abs(v - r_v) < 1e-6 for v, r_v in zip(vals, ref)))
                return out
            return check

        chk = make_check(r_C0, curves)
        if chk() == [True, False, False, False, False]:
            break

    reasons = [
        ("orientation", "This curve goes from $B$ to $A$, which reverses the sign of the line integral."),
        ("concept", "This curve returns to $A$ at $t = 1$, so it is a closed loop with integral $0$."),
        ("coordinates", "This shifted curve has the same displacement vector $B - A$, but different endpoints."),
        ("misread", "This curve starts at $A$ with the same length as $C_0$, but does not end at $B$."),
    ]
    return Q(
        stem=rf"Let $C_0$ be the straight line segment from $A({x0}, {y0})$ to $B({x1}, {y1})$. Which oriented curve $C$ must satisfy $\int_C \mathbf F \cdot d\mathbf r = \int_{{C_0}} \mathbf F \cdot d\mathbf r$ for every conservative vector field $\mathbf F$ on $\mathbb R^2$?",
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            r"For a conservative field $\mathbf F = \nabla\varphi$ on $\mathbb R^2$, $\int_C \mathbf F \cdot d\mathbf r = \varphi(\mathbf r(1)) - \varphi(\mathbf r(0))$ depends only on the initial and terminal points.",
            rf"Evaluating at $t = 0$ and $t = 1$, only {opts[0]} starts at $A({x0}, {y0})$ and ends at $B({x1}, {y1})$.",
            rf"Therefore {opts[0]} always gives the same integral as $C_0$.",
        ],
        idea=r"Path independence for conservative fields means two curves always give the same line integral when they share the same start point and the same end point in the same order.",
        hints=[
            r"What property of a curve determines $\int_C \nabla\varphi \cdot d\mathbf r$?",
            r"Evaluate each parametrization at $t = 0$ and $t = 1$ to check its start and end points.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 7. FTLI (Level 2, sign-orientation, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.path_algebra", ["ftli", "potentials"], 2, "sign-orientation", 75,
        "Combining oriented line integrals of a conservative field")
def path_algebra(rng):
    while True:
        pts = rng.choice([("P", "Q", "R", "S"), ("A", "B", "C", "D")])
        w1 = nz(rng, -9, 9)
        w2 = nz(rng, -9, 9)
        w3 = nz(rng, -9, 9)
        s1, s2, s3 = rng.choice([(1, -1, 1), (-1, 1, 1), (1, 1, -1), (-1, -1, 1), (1, -1, -1)])
        target_sign = rng.choice([1, -1])

        d1 = s1 * w1
        d2 = s2 * w2
        d3 = s3 * w3
        ans = sp.Integer(target_sign * (d1 + d2 + d3))
        if ans == 0:
            continue

        wrong = [
            (-ans, "orientation", "The overall orientation between the start and end points was reversed."),
            (sp.Integer(target_sign * (w1 + w2 + w3)), "orientation",
             "The three given values were added as if every curve ran along the chain in the same direction"
             + ("." if target_sign == 1 else ", and only the final reversal of $\\Gamma$ was taken into account.")),
            (sp.Integer(target_sign * (-d1 + d2 + d3)), "sign",
             "The orientation sign on the first given path was applied backwards."),
            (sp.Integer(target_sign * (d1 + d2 - d3)), "sign",
             "The orientation sign on the third given path was applied backwards."),
        ]
        if _expr_distinct([ans, *[w[0] for w in wrong]]):
            break

    # Independent check: build an explicit conservative field F = grad(a*x + b*y + c*x*y)
    # on P0=(0,0), P1=(1,0), P2=(0,1), P3=(1,1) matching all 3 path integrals, then integrate numerically.
    a_c = d1
    b_c = d1 + d2
    c_c = d3 - d1
    F_syn = [sp.Integer(a_c) + sp.Integer(c_c) * Y, sp.Integer(b_c) + sp.Integer(c_c) * X]
    r_syn = [T, T**2] if target_sign == 1 else [1 - T, (1 - T)**2]
    chk = float(_num_line_2d(F_syn, r_syn, 0, 1))

    p0, p1, p2, p3 = pts
    seg_desc = [
        (p0, p1, w1) if s1 == 1 else (p1, p0, w1),
        (p1, p2, w2) if s2 == 1 else (p2, p1, w2),
        (p2, p3, w3) if s3 == 1 else (p3, p2, w3),
    ]
    start_p, end_p = (p0, p3) if target_sign == 1 else (p3, p0)
    space_txt = rng.choice([r"\mathbb R^2", r"\mathbb R^3"])

    return Q(
        stem=(
            rf"Suppose $\mathbf F$ is a conservative vector field on ${space_txt}$. The smooth curve $C_1$ runs from ${seg_desc[0][0]}$ to ${seg_desc[0][1]}$,"
            rf" $C_2$ runs from ${seg_desc[1][0]}$ to ${seg_desc[1][1]}$, and $C_3$ runs from ${seg_desc[2][0]}$ to ${seg_desc[2][1]}$, with"
            rf" $\int_{{C_1}} \mathbf F \cdot d\mathbf r = {seg_desc[0][2]}$,"
            rf" $\int_{{C_2}} \mathbf F \cdot d\mathbf r = {seg_desc[1][2]}$,"
            rf" and $\int_{{C_3}} \mathbf F \cdot d\mathbf r = {seg_desc[2][2]}$."
            rf" Find $\int_\Gamma \mathbf F \cdot d\mathbf r$ along any smooth curve $\Gamma$ from ${start_p}$ to ${end_p}$."
        ),
        answer=ans,
        distractors=wrong,
        solution=[
            rf"Let $\varphi$ be a potential for $\mathbf F$. Then $\varphi({p1}) - \varphi({p0}) = {d1}$, $\varphi({p2}) - \varphi({p1}) = {d2}$, and $\varphi({p3}) - \varphi({p2}) = {d3}$ (reversing a curve negates its integral).",
            rf"Telescoping gives $\varphi({p3}) - \varphi({p0}) = ({d1}) + ({d2}) + ({d3}) = {d1 + d2 + d3}$.",
            rf"Since $\Gamma$ goes from ${start_p}$ to ${end_p}$, $\int_\Gamma \mathbf F \cdot d\mathbf r = \varphi({end_p}) - \varphi({start_p}) = {tex(ans)}$.",
        ],
        idea=r"For a conservative field, reversing a path flips the sign of its line integral, and integrals along a chain of endpoints telescope.",
        hints=[
            r"Write each given integral as $\varphi(\text{end}) - \varphi(\text{start})$ for a potential $\varphi$.",
            r"Flip the sign of any segment whose orientation runs opposite to your chain from start to end.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 8. Potentials (Level 3, compute, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.potential_3d", ["potentials", "conservative-test"], 3, "compute", 120,
        "Finding a 3D potential function")
def potential_3d(rng):
    while True:
        case = rng.randrange(3)
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -4, 4)
        c0 = nz(rng, -5, 5)
        if case == 0:
            part_x = a * X**2 * Y + b * X * Z**2
            rem_yz = c * Y * Z
            pure_z = d * Z**2
        elif case == 1:
            part_x = a * X * Y * Z + b * X**2
            rem_yz = c * Y * Z**2
            pure_z = d * Z
        else:
            m_val = rng.choice([1, 2])
            part_x = a * X * Y * sp.exp(m_val * Z) + b * X**2
            rem_yz = c * Y * Z
            pure_z = d * Z**2

        phi = part_x + rem_yz + pure_z + c0
        f_expr = sp.diff(phi, X)
        g_expr = sp.diff(phi, Y)
        h_expr = sp.diff(phi, Z)

        naive = sp.integrate(f_expr, X) + sp.integrate(g_expr, Y) + sp.integrate(h_expr, Z) + c0
        wrong = [
            (naive, "concept",
             "Adding $\\int f\\,dx + \\int g\\,dy + \\int h\\,dz$ counts shared multivariable terms multiple times."),
            (phi - pure_z, "formula",
             "The pure $z$-term from matching $\\varphi_z = h$ was omitted."),
            (phi - 2 * pure_z, "sign",
             "The sign of the pure $z$-term was reversed when integrating the remainder in $h$."),
            (phi - c0, "misread",
             "The initial condition for $\\varphi(0,0,0)$ was ignored and the constant was set to $0$."),
        ]
        if _expr_distinct([phi, *[w[0] for w in wrong]]):
            break

    # Independent check: FTLI along the 3-segment path (0,0,0)->(x,0,0)->(x,y,0)->(x,y,z)
    phi_chk = (c0
               + sp.integrate(f_expr.subs({X: U, Y: 0, Z: 0}), (U, 0, X))
               + sp.integrate(g_expr.subs({Y: V, Z: 0}), (V, 0, Y))
               + sp.integrate(h_expr.subs({Z: W}), (W, 0, Z)))
    step2_phi = part_x + rem_yz
    return Q(
        stem=rf"The vector field $\mathbf F(x,y,z) = {vec([f_expr, g_expr, h_expr])}$ is conservative on $\mathbb R^3$. Find the potential function $\varphi(x,y,z)$ satisfying $\varphi(0,0,0) = {c0}$.",
        answer=phi,
        distractors=wrong,
        solution=[
            rf"Integrate $\varphi_x = f$ with respect to $x$: $\varphi(x,y,z) = {tex(part_x)} + p(y,z)$.",
            rf"Match $\varphi_y = g$: $p_y(y,z) = {tex(sp.diff(rem_yz, Y))}$, so $p(y,z) = {tex(rem_yz)} + q(z)$ and $\varphi = {tex(step2_phi)} + q(z)$.",
            rf"Match $\varphi_z = h$: $q'(z) = {tex(sp.diff(pure_z, Z))}$, so $q(z) = {tex(pure_z)} + C$. Using $\varphi(0,0,0) = {c0}$ gives $\varphi(x,y,z) = {tex(phi)}$.",
        ],
        idea=r"In 3D, recover a potential step by step: integrate in $x$ up to $p(y,z)$, match $\varphi_y = g$ up to $q(z)$, then match $\varphi_z = h$ up to a constant.",
        hints=[
            r"Integrate the first component with respect to $x$ and add an unknown function $p(y,z)$.",
            r"Differentiate with respect to $y$ and set equal to $g$ to find $p(y,z)$ up to $q(z)$.",
            r"Differentiate with respect to $z$, match $h$, and apply $\varphi(0,0,0)$.",
        ],
        check=phi_chk,
    )


# ---------------------------------------------------------------------------
# 9. Conservative test (Level 3, reverse, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.find_param_3d", ["conservative-test", "higher-partials"], 3, "reverse", 105,
        "Parameters making a 3D vector field conservative")
def find_param_3d(rng):
    a_sym, b_sym = sp.symbols("a b", real=True)
    while True:
        case = rng.randrange(2)
        if case == 0:
            a0 = nz(rng, -4, 4)
            c3 = nz(rng, -4, 4)
            b0 = 2 * c3
            c1 = 2 * a0
            c2 = nz(rng, -3, 3)
            c4 = nz(rng, -3, 3)
            c5 = nz(rng, -3, 3)
            if abs(a0) == abs(b0):
                continue
            f_sym = c1 * X * Y + c2 * Y * Z + c3 * Z**2
            g_sym = a_sym * X**2 + c2 * X * Z + c4 * Y
            h_sym = b_sym * X * Z + c2 * X * Y + c5 * Z
            ans = sp.Tuple(sp.Integer(a0), sp.Integer(b0))
            wrong = [
                (sp.Tuple(sp.Integer(b0), sp.Integer(a0)), "misread",
                 "The values of $a$ and $b$ were placed in the wrong order."),
                (sp.Tuple(sp.Integer(c1), sp.Integer(c3)), "formula",
                 "The coefficients were matched directly without differentiating $x^2$ and $z^2$."),
                (sp.Tuple(sp.Integer(2 * c1), sp.Rational(c3, 2)), "algebra",
                 "The factor of $2$ was multiplied instead of divided for $a$, and divided instead of multiplied for $b$."),
                (sp.Tuple(sp.Integer(-a0), sp.Integer(b0)), "sign",
                 "A sign error was made when setting $f_y = g_x$."),
            ]
            loop2 = [1 + sp.Rational(1, 2) * sp.cos(T), sp.Integer(1), 1 + sp.Rational(1, 2) * sp.sin(T)]
            sol = [
                rf"On $\mathbb R^3$, $\mathbf F = \langle f, g, h \rangle$ is conservative iff $f_y = g_x$, $f_z = h_x$, and $g_z = h_y$.",
                rf"$f_y = {tex(sp.diff(f_sym, Y))}$ and $g_x = {tex(sp.diff(g_sym, X))}$ give $2a = {c1}$, so $a = {a0}$.",
                rf"$f_z = {tex(sp.diff(f_sym, Z))}$ and $h_x = {tex(sp.diff(h_sym, X))}$ give $b = {b0}$ (and $g_z = {tex(sp.diff(g_sym, Z))} = h_y$ holds). Thus $(a, b) = ({a0}, {b0})$.",
            ]
        else:
            a0 = nz(rng, -3, 3)
            b0 = nz(rng, -3, 3)
            if abs(a0) == abs(b0):
                continue
            c1 = 2 * a0
            c4 = 3 * b0
            c2 = nz(rng, -3, 3)
            c5 = nz(rng, -3, 3)
            f_sym = c1 * X * Y + c2 * X * Z**2
            g_sym = a_sym * X**2 + c4 * Y**2 * Z
            h_sym = c2 * X**2 * Z + b_sym * Y**3 + c5 * Z
            ans = sp.Tuple(sp.Integer(a0), sp.Integer(b0))
            wrong = [
                (sp.Tuple(sp.Integer(b0), sp.Integer(a0)), "misread",
                 "The values of $a$ and $b$ were swapped."),
                (sp.Tuple(sp.Integer(c1), sp.Integer(c4)), "formula",
                 "The coefficients were set equal without differentiating $x^2$ and $y^3$."),
                (sp.Tuple(sp.Integer(a0), sp.Integer(c4)), "calculation",
                 "The factor of $3$ from differentiating $y^3$ in $h_y$ was omitted."),
                (sp.Tuple(sp.Integer(-a0), sp.Integer(-b0)), "sign",
                 "The signs were reversed when solving the cross-partial equations."),
            ]
            loop2 = [sp.Integer(1), 1 + sp.Rational(1, 2) * sp.cos(T), 1 + sp.Rational(1, 2) * sp.sin(T)]
            sol = [
                r"On $\mathbb R^3$, $\mathbf F = \langle f, g, h \rangle$ is conservative iff $f_y = g_x$, $f_z = h_x$, and $g_z = h_y$.",
                rf"$f_y = {c1}x$ and $g_x = 2ax$ give $a = {a0}$, while $f_z = {2 * c2}xz = h_x$ already holds.",
                rf"$g_z = {c4}y^2$ and $h_y = 3by^2$ give $b = {b0}$. Thus $(a, b) = ({a0}, {b0})$.",
            ]

        if not _expr_distinct([ans, *[w[0] for w in wrong]]):
            continue

        # Independent check: solve the 2x2 zero-circulation linear system along two 3D closed loops
        F_sym = [f_sym, g_sym, h_sym]
        F0 = [c_e.subs({a_sym: 0, b_sym: 0}) for c_e in F_sym]
        Fa = [sp.diff(c_e, a_sym) for c_e in F_sym]
        Fb = [sp.diff(c_e, b_sym) for c_e in F_sym]
        loop1 = [1 + sp.Rational(1, 2) * sp.cos(T), 1 + sp.Rational(1, 2) * sp.sin(T), sp.Integer(1)]
        m00 = _num_line_3d(Fa, loop1, 0, 2 * sp.pi)
        m01 = _num_line_3d(Fb, loop1, 0, 2 * sp.pi)
        r0 = -_num_line_3d(F0, loop1, 0, 2 * sp.pi)
        m10 = _num_line_3d(Fa, loop2, 0, 2 * sp.pi)
        m11 = _num_line_3d(Fb, loop2, 0, 2 * sp.pi)
        r1 = -_num_line_3d(F0, loop2, 0, 2 * sp.pi)
        det = m00 * m11 - m01 * m10
        if abs(det) > 1e-4:
            a_chk = float((r0 * m11 - r1 * m01) / det)
            b_chk = float((m00 * r1 - m10 * r0) / det)
            chk = sp.Tuple(a_chk, b_chk)
            break

    return Q(
        stem=rf"Find the ordered pair $(a, b)$ of constants for which $\mathbf F(x,y,z) = {vec([f_sym, g_sym, h_sym])}$ is conservative on $\mathbb R^3$.",
        answer=ans,
        distractors=wrong,
        solution=sol,
        idea=r"A smooth vector field $\langle f, g, h \rangle$ on $\mathbb R^3$ is conservative if and only if all three cross-partial pairs match ($f_y = g_x$, $f_z = h_x$, $g_z = h_y$, i.e., $\nabla\times\mathbf F = \mathbf 0$).",
        hints=[
            r"In 3D, check all three equations $f_y = g_x$, $f_z = h_x$, and $g_z = h_y$.",
            r"Equate matching variable terms in each equation to solve for $a$ and $b$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 10. FTLI (Level 3, compute, computational)
# ---------------------------------------------------------------------------
@family("vec_conservative.ftli_ugly_path_3d", ["ftli", "potentials", "work-integrals"], 3, "compute", 120,
        "Work of a 3D conservative field along a space curve")
def ftli_ugly_path_3d(rng):
    while True:
        case = rng.randrange(2)
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -3, 3)
        x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        x1, y1, z1 = rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)
        if (x0, y0, z0) == (x1, y1, z1):
            continue

        if case == 0:
            phi = a * X * Y * Z + b * X**2 + c * Y * Z + d * Z**2
            pure_z = d * Z**2
        else:
            phi = a * X * Y * sp.cos(sp.pi * Z) + b * X * Z + c * Y**2 + d * Z
            pure_z = d * Z

        F_vec = [sp.diff(phi, X), sp.diff(phi, Y), sp.diff(phi, Z)]
        subA = {X: x0, Y: y0, Z: z0}
        subB = {X: x1, Y: y1, Z: z1}
        phiA = sp.simplify(phi.subs(subA))
        phiB = sp.simplify(phi.subs(subB))
        ans = sp.simplify(phiB - phiA)
        if ans == 0 or phiA == 0:
            continue

        naive = sp.integrate(F_vec[0], X) + sp.integrate(F_vec[1], Y) + sp.integrate(F_vec[2], Z)
        d_double = sp.simplify(naive.subs(subB) - naive.subs(subA))
        d_no_z = sp.simplify((phi - pure_z).subs(subB) - (phi - pure_z).subs(subA))

        wrong = [
            (sp.simplify(phiA - phiB), "orientation",
             "The endpoints were subtracted in reverse order, giving $\\varphi(A) - \\varphi(B)$."),
            (phiB, "formula",
             "Only the terminal value $\\varphi(B)$ was evaluated, omitting $-\\varphi(A)$."),
            (d_double, "concept",
             "Shared terms were counted multiple times when building the potential function."),
            (d_no_z, "calculation",
             "The pure $z$-term of the potential was dropped before evaluating at the endpoints."),
        ]
        if not _expr_distinct([ans, *[w[0] for w in wrong]]):
            continue

        w1, w2, w3 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        rx = x0 + (x1 - x0) * T + w1 * sp.sin(sp.pi * T)
        ry = y0 + (y1 - y0) * T**2 + w2 * T * (1 - T)
        rz = z0 + (z1 - z0) * T**3 + w3 * sp.sin(2 * sp.pi * T)
        break

    # Independent check: direct numerical 3D line integral along r(t)
    chk = float(_num_line_3d(F_vec, [rx, ry, rz], 0, 1))
    from_x = sp.expand(sp.integrate(F_vec[0], X))
    rest = sp.expand(phi - from_x)
    return Q(
        stem=(
            rf"Find the work $\int_C \mathbf F \cdot d\mathbf r$ done by the force field $\mathbf F(x,y,z) = {vec(F_vec)}$"
            rf" along the space curve $C$ given by $\mathbf r(t) = {vec([rx, ry, rz])}$ for $0 \le t \le 1$."
        ),
        answer=ans,
        distractors=wrong,
        solution=[
            rf"The cross partials match: $f_y = g_x = {tex(sp.diff(F_vec[0], Y))}$, $f_z = h_x = {tex(sp.diff(F_vec[0], Z))}$ and $g_z = h_y = {tex(sp.diff(F_vec[1], Z))}$. So $\mathbf F$ is conservative on $\mathbb R^3$.",
            rf"Integrating $f$ with respect to $x$ gives $\varphi = {tex(from_x)} + p(y,z)$. Matching $\varphi_y = g$ and $\varphi_z = h$ gives $p(y,z) = {tex(rest)}$ (taking the constant as $0$), so $\varphi(x,y,z) = {tex(phi)}$.",
            rf"The endpoints are$A = \mathbf r(0) = ({x0}, {y0}, {z0})$ and $B = \mathbf r(1) = ({x1}, {y1}, {z1})$.",
            rf"By the Fundamental Theorem of Line Integrals, $\int_C \mathbf F \cdot d\mathbf r = \varphi(B) - \varphi(A) = ({tex(phiB)}) - ({tex(phiA)}) = {tex(ans)}$.",
        ],
        idea=r"Before trying to integrate along a complicated 3D parametrization, check whether $\mathbf F$ is conservative; if it is, use $\varphi(\mathbf r(b)) - \varphi(\mathbf r(a))$.",
        hints=[
            r"Test the three cross-partial conditions to see whether $\mathbf F$ is conservative on $\mathbb R^3$.",
            r"Find a potential $\varphi(x,y,z)$ and evaluate $\mathbf r(0)$ and $\mathbf r(1)$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 11. FTLI (Level 3, missing-info, conceptual)
# ---------------------------------------------------------------------------
@family("vec_conservative.noncons_missing_info", ["ftli", "conservative-test"], 3, "missing-info", 90,
        "When endpoints alone do not determine a line integral")
def noncons_missing_info(rng):
    while True:
        case = rng.randrange(2)
        x0, y0 = rng.randint(-2, 1), rng.randint(-2, 1)
        x1, y1 = rng.randint(2, 4), rng.randint(2, 4)
        if case == 0:
            a = nz(rng, -3, 3)
            b = nz(rng, -3, 3)
            c = -b if rng.randrange(2) == 0 else nz(rng, -3, 3)
            if b == c:
                continue
            d = a
            f_expr = a * X + b * Y
            g_expr = c * X + d * Y
        else:
            a = nz(rng, -2, 2)
            b = nz(rng, -2, 2)
            f_expr = a * X**2 + 2 * b * X * Y
            g_expr = 2 * a * X * Y + b * Y**2

        r_line = [x0 + (x1 - x0) * T, y0 + (y1 - y0) * T]
        r_para = [x0 + (x1 - x0) * T, y0 + (y1 - y0) * T + T * (1 - T)]

        # Symbolic values for straight segment and horizontal-then-vertical L-path
        val_line = sp.simplify(
            sp.integrate(f_expr.subs({X: r_line[0], Y: r_line[1]}) * (x1 - x0)
                         + g_expr.subs({X: r_line[0], Y: r_line[1]}) * (y1 - y0), (T, 0, 1))
        )
        val_L = sp.simplify(
            sp.integrate(f_expr.subs({X: U, Y: y0}), (U, x0, x1))
            + sp.integrate(g_expr.subs({X: x1, Y: V}), (V, y0, y1))
        )
        if val_line == val_L or val_line == 0 or val_L == 0:
            continue

        opts = [
            r"Not enough information: $f_y \ne g_x$, so $\mathbf F$ is not conservative and $\int_C \mathbf F \cdot d\mathbf r$ depends on the path $C$.",
            rf"Enough information: the integral must equal ${tex(val_line)}$, the value along the straight line segment from $A$ to $B$.",
            rf"Enough information: the integral must equal ${tex(val_L)}$, the value along the horizontal-then-vertical path from $A$ to $B$.",
            r"Enough information: because $A$ and $B$ are fixed, $\int_C \mathbf F \cdot d\mathbf r = 0$ for every curve from $A$ to $B$.",
            r"Not enough information: $\mathbf F$ is conservative, but we also need the value of a potential function $\varphi$ at $A$.",
        ]
        if not _str_distinct(opts):
            continue

        def make_check(f_c, g_c, r_l, r_p, a_pt, b_pt, vl_exp, vL_exp):
            def check():
                fy_eq_gx = sp.simplify(sp.diff(f_c, Y) - sp.diff(g_c, X)) == 0
                i_line = _num_line_2d([f_c, g_c], r_l, 0, 1)
                i_para = _num_line_2d([f_c, g_c], r_p, 0, 1)
                i_L1 = _num_line_2d([f_c, g_c], [a_pt[0] + (b_pt[0] - a_pt[0]) * T, sp.Integer(a_pt[1])], 0, 1)
                i_L2 = _num_line_2d([f_c, g_c], [sp.Integer(b_pt[0]), a_pt[1] + (b_pt[1] - a_pt[1]) * T], 0, 1)
                i_L = i_L1 + i_L2
                path_indep = abs(i_line - i_L) < 1e-6 and abs(i_line - i_para) < 1e-6
                return [
                    (not fy_eq_gx) and (not path_indep),
                    path_indep and abs(i_line - float(vl_exp)) < 1e-6,
                    path_indep and abs(i_L - float(vL_exp)) < 1e-6,
                    abs(i_line) < 1e-6 and abs(i_L) < 1e-6 and abs(i_para) < 1e-6,
                    fy_eq_gx,
                ]
            return check

        chk = make_check(f_expr, g_expr, r_line, r_para, (x0, y0), (x1, y1), val_line, val_L)
        if chk() == [True, False, False, False, False]:
            break

    reasons = [
        ("theorem", "Replacing $C$ by the straight segment is valid only when $\\mathbf F$ is conservative."),
        ("concept", "Different paths between $A$ and $B$ give different integrals when $\\mathbf F$ is not conservative."),
        ("misread", "Line integrals vanish around closed loops of conservative fields, not along open paths of non-conservative fields."),
        ("formula", "Here $\\mathbf F$ is not conservative, and even for a conservative field the additive constant in $\\varphi$ cancels in $\\varphi(B) - \\varphi(A)$."),
    ]
    return Q(
        stem=(
            rf"Let $\mathbf F(x,y) = {vec([f_expr, g_expr])}$ on $\mathbb R^2$. A student wants to evaluate"
            rf" $\int_C \mathbf F \cdot d\mathbf r$ along a smooth curve $C$ from $A({x0}, {y0})$ to $B({x1}, {y1})$,"
            r" with no other description of $C$ given. Which conclusion is correct?"
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            rf"Test whether $\mathbf F$ is conservative: $f_y = {tex(sp.diff(f_expr, Y))}$ and $g_x = {tex(sp.diff(g_expr, X))}$, so $f_y \ne g_x$.",
            rf"Because $\mathbf F$ is not conservative, the integral is path-dependent (for example, the straight segment gives ${tex(val_line)}$ while the L-shaped path gives ${tex(val_L)}$).",
            opts[0],
        ],
        idea=r"Endpoints alone determine a line integral only when the vector field is conservative; otherwise the path itself must be specified.",
        hints=[
            r"First test whether $\mathbf F$ is conservative using $f_y = g_x$.",
            r"Remember that $f_x = g_y$ is not the conservative test; check the cross partials $f_y$ and $g_x$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 12. Conservative test (Level 4, invalid-use, conceptual) — Vortex with hole
# ---------------------------------------------------------------------------
@family("vec_conservative.vortex_hole", ["conservative-test", "ftli", "work-integrals"], 4, "invalid-use", 105,
        "Vortex field with a hole in its domain")
def vortex_hole(rng):
    while True:
        c = nz(rng, -4, 4)
        x0, y0 = rng.choice([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, -1), (-1, 1), (2, -1)])
        R = rng.choice([2, 3, 4])
        ccw = rng.choice([True, False])

        denom = (X - x0)**2 + (Y - y0)**2
        f_expr = -c * (Y - y0) / denom
        g_expr = c * (X - x0) / denom
        orient_txt = "counterclockwise" if ccw else "clockwise"
        val = (2 * c if ccw else -2 * c) * sp.pi

        opts = [
            rf"$f_y = g_x$ holds on $D$, but $D$ has a hole at $({x0}, {y0})$, so this does not guarantee that $\mathbf F$ is conservative. In fact $\oint_C \mathbf F \cdot d\mathbf r = {tex(val)}$, so $\mathbf F$ is not conservative on $D$.",
            r"The student is right: because $f_y = g_x$ everywhere on $D$, $\mathbf F$ is conservative on $D$ and $\oint_C \mathbf F \cdot d\mathbf r = 0$.",
            r"The student differentiated incorrectly: $f_y \ne g_x$ on $D$, which is why $\oint_C \mathbf F \cdot d\mathbf r \ne 0$.",
            rf"$f_y = g_x$ holds on $D$ and $\mathbf F$ is not conservative on $D$, but $\oint_C \mathbf F \cdot d\mathbf r = {tex(-val)}$.",
            rf"$f_y = g_x$ holds on $D$ and $\mathbf F$ is not conservative on $D$, and the circulation is proportional to the radius of $C$, which gives $\oint_C \mathbf F \cdot d\mathbf r = {tex(val * R)}$.",
        ]
        if not _str_distinct(opts):
            continue

        def make_check(f_c, g_c, cx, cy, rad, is_ccw, exp_val):
            def check():
                fy_eq_gx = sp.simplify(sp.diff(f_c, Y) - sp.diff(g_c, X)) == 0
                sgn = 1 if is_ccw else -1
                r_R = [cx + rad * sp.cos(T), cy + sgn * rad * sp.sin(T)]
                r_R2 = [cx + (rad + 1) * sp.cos(T), cy + sgn * (rad + 1) * sp.sin(T)]
                i_R = _num_line_2d([f_c, g_c], r_R, 0, 2 * sp.pi)
                i_R2 = _num_line_2d([f_c, g_c], r_R2, 0, 2 * sp.pi)
                ev = float(sp.N(exp_val))
                return [
                    fy_eq_gx and abs(i_R) > 1e-3 and abs(i_R - ev) < 1e-6,
                    fy_eq_gx and abs(i_R) < 1e-6,
                    (not fy_eq_gx) and abs(i_R) > 1e-3,
                    fy_eq_gx and abs(i_R) > 1e-3 and abs(i_R - (-ev)) < 1e-6,
                    fy_eq_gx and abs(i_R - i_R2) > 1e-3 and abs(i_R - ev * rad) < 1e-6,
                ]
            return check

        chk = make_check(f_expr, g_expr, x0, y0, R, ccw, val)
        if chk() == [True, False, False, False, False]:
            break

    reasons = [
        ("theorem", "Equal cross partials $f_y = g_x$ guarantee conservativeness only on a simply connected domain without holes."),
        ("calculation", "Computing the quotient rule carefully shows $f_y = g_x$ at every point of $D$."),
        ("orientation", "The sign of the circulation does not match the stated orientation of the circle $C$."),
        ("formula", rf"Dividing by the radius ${R}$ instead of its square ${R**2}$ leaves an extra factor ${R}$. In fact ${R**2}$ cancels completely and the circulation does not depend on the radius."),
    ]
    sgn_int = c if ccw else -c
    return Q(
        stem=(
            rf"Consider the vector field $\mathbf F(x,y) = {vec([f_expr, g_expr])}$ on its natural domain"
            rf" $D = \mathbb R^2 \setminus \{{({x0}, {y0})\}}$,"
            rf" and let $C$ be the circle ${tex(denom)} = {R**2}$ oriented {orient_txt}."
            r" A student verifies $f_y = g_x$ on $D$ and claims $\oint_C \mathbf F \cdot d\mathbf r = 0$."
            r" Which statement is correct?"
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            rf"On $D$, both $f_y$ and $g_x$ equal ${tex(sp.simplify(sp.diff(f_expr, Y)))}$, so $f_y = g_x$ truly holds on $D$.",
            rf"However, $D$ is not simply connected because it is missing the point $({x0}, {y0})$ enclosed by $C$, so the cross-partials theorem does not apply.",
            rf"Parametrize $C$ ({orient_txt}) by $\mathbf r(t) = {vec([x0 + R * sp.cos(T), y0 + (R if ccw else -R) * sp.sin(T)])}$, $0 \le t \le 2\pi$. Then $\mathbf F(\mathbf r(t))\cdot \mathbf r'(t) = {sgn_int}$, so $\oint_C \mathbf F \cdot d\mathbf r = {tex(val)}$ for every radius. A nonzero integral around a closed curve shows that $\mathbf F$ is not conservative on $D$.",
        ],
        idea=r"The condition $f_y = g_x$ implies a field is conservative only on a simply connected domain; a hole enclosed by a loop can give nonzero circulation.",
        hints=[
            r"Check both hypotheses of the cross-partials test: $f_y = g_x$ and the topology of the domain $D$.",
            r"Parametrize the circle $C$ directly with polar angles around the center to find $\oint_C \mathbf F \cdot d\mathbf r$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 13. FTLI (Level 4, multi-topic, computational) — Closed loop split
# ---------------------------------------------------------------------------
@family("vec_conservative.closed_loop_split", ["ftli", "conservative-test", "work-integrals"], 4, "multi-topic", 120,
        "Closed-loop integral by splitting off a conservative field")
def closed_loop_split(rng):
    while True:
        R = rng.choice([3, 4, 5])
        ccw = rng.choice([True, False])
        k = nz(rng, -4, 4)
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        phi_case = rng.randrange(3)
        if phi_case == 0:
            phi1 = a * sp.exp(X) * sp.sin(Y) + b * X**3 * Y
        elif phi_case == 1:
            phi1 = a * X**2 * sp.cos(Y) + b * X * Y**3
        else:
            phi1 = a * sp.sin(X) * sp.cos(Y) + b * X**2 * Y**2

        mode = rng.randrange(3)
        if mode == 0:
            F2 = [-k * Y, k * X]
            ans = (2 if ccw else -2) * k * R**2 * sp.pi
            d_factor = ans / 2
            d_factor_msg = "A factor of $2$ was dropped when integrating $\\sin^2 t + \\cos^2 t$ from $0$ to $2\\pi$."
        elif mode == 1:
            F2 = [sp.Integer(0), k * X]
            ans = (1 if ccw else -1) * k * R**2 * sp.pi
            d_factor = 2 * ans
            d_factor_msg = "The integral of $\\cos^2 t$ over $[0, 2\\pi]$ is $\\pi$, not $2\\pi$."
        else:
            F2 = [-k * Y, sp.Integer(0)]
            ans = (1 if ccw else -1) * k * R**2 * sp.pi
            d_factor = 2 * ans
            d_factor_msg = "The integral of $\\sin^2 t$ over $[0, 2\\pi]$ is $\\pi$, not $2\\pi$."

        F_cons = [sp.diff(phi1, X), sp.diff(phi1, Y)]
        F_full = [F_cons[0] + F2[0], F_cons[1] + F2[1]]

        wrong = [
            (sp.Integer(0), "theorem",
             "Assuming the entire field is conservative around the closed loop ignores the non-conservative linear part."),
            (-ans, "orientation",
             "The orientation of the circle $C$ was reversed, flipping the sign of the integral."),
            (sp.simplify(ans / R), "formula",
             rf"Using ${R}$ instead of ${R**2}$ omits one radius factor from $\mathbf F(\mathbf r(t)) \cdot \mathbf r'(t)$."),
            (sp.simplify(d_factor), "calculation", d_factor_msg),
        ]
        if _expr_distinct([ans, *[w[0] for w in wrong]]):
            break

    sgn = 1 if ccw else -1
    r_circ = [R * sp.cos(T), sgn * R * sp.sin(T)]
    orient_txt = "counterclockwise" if ccw else "clockwise"
    # Independent check: numerical integration of the FULL unsplit field around C
    chk = float(_num_line_2d(F_full, r_circ, 0, 2 * sp.pi))
    curl2 = 2 * k if mode == 0 else k
    integrand = sgn * k * R**2 * [sp.Integer(1), sp.cos(T)**2, sp.sin(T)**2][mode]
    trig_int = [r"\int_0^{2\pi} 1\,dt = 2\pi", r"\int_0^{2\pi} \cos^2 t\,dt = \pi", r"\int_0^{2\pi} \sin^2 t\,dt = \pi"][mode]
    return Q(
        stem=(
            rf"Evaluate $\oint_C \mathbf F \cdot d\mathbf r$, where $\mathbf F(x,y) = {vec(F_full)}$"
            rf" and $C$ is the circle $x^2 + y^2 = {R**2}$ oriented {orient_txt}."
        ),
        answer=ans,
        distractors=wrong,
        solution=[
            rf"Here $g_x - f_y = {curl2}$, so $\mathbf F$ is not conservative, but only the linear terms cause this. Split $\mathbf F = \mathbf F_1 + \mathbf F_2$ with $\mathbf F_1 = \nabla({tex(phi1)})$ and $\mathbf F_2 = {vec(F2)}$.",
            r"Because $\mathbf F_1$ is conservative on $\mathbb R^2$ and $C$ is closed, the Fundamental Theorem of Line Integrals gives $\oint_C \mathbf F_1 \cdot d\mathbf r = 0$.",
            rf"Parametrize $C$ ({orient_txt}) by $\mathbf r(t) = {vec(r_circ)}$, $0 \le t \le 2\pi$. Then $\mathbf F_2(\mathbf r(t)) \cdot \mathbf r'(t) = {tex(integrand)}$. Since ${trig_int}$, $\oint_C \mathbf F \cdot d\mathbf r = {tex(ans)}$.",
        ],
        idea=r"Around a closed loop, any conservative part of a vector field contributes $0$ by FTLI, leaving only the non-conservative remainder to integrate.",
        hints=[
            r"Check $g_x - f_y$: notice that most terms cancel, leaving a constant.",
            r"Separate $\mathbf F$ into a gradient field $\nabla\varphi$ (whose closed-loop integral is $0$) plus a simple linear field, then parametrize the circle.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 14. Potentials (Level 5, unfamiliar, computational) — 3D radial field work
# ---------------------------------------------------------------------------
@family("vec_conservative.radial_work_3d", ["potentials", "ftli", "conservative-test"], 5, "unfamiliar", 135,
        "Work of a central inverse-power field in space")
def radial_work_3d(rng):
    buckets = {
        1: [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0)],
        2: [(2, 0, 0), (0, -2, 0), (0, 0, 2)],
        3: [(1, 2, 2), (2, -1, 2), (-2, 2, 1), (0, 0, 3)],
        5: [(3, 4, 0), (0, 3, -4), (4, 0, 3)],
        6: [(2, 4, 4), (-4, 2, 4)],
    }
    radii = [1, 2, 3, 5, 6]

    while True:
        p = rng.choice([3, 4, 5])
        k = nz(rng, -6, 6)
        r1 = rng.choice(radii)
        r2 = rng.choice([r for r in radii if r != r1])
        A = rng.choice(buckets[r1])
        B = rng.choice(buckets[r2])
        # Ensure A and B are not collinear with the origin so straight segment avoids (0,0,0)
        cross = (A[1] * B[2] - A[2] * B[1],
                 A[2] * B[0] - A[0] * B[2],
                 A[0] * B[1] - A[1] * B[0])
        if cross == (0, 0, 0):
            continue

        # phi(r) = k / (2 - p) * r^(2 - p)
        phi_r = lambda r_val: sp.Rational(k, 2 - p) * sp.Integer(r_val)**(2 - p)
        ans = sp.simplify(phi_r(r2) - phi_r(r1))
        if ans == 0:
            continue

        d_wrong_exp = sp.simplify(sp.Rational(k, 1 - p) * (sp.Integer(r2)**(1 - p) - sp.Integer(r1)**(1 - p)))
        if p == 3:
            # 1/(p - 2) = 1 here, so dropping it is no mistake; use the un-integrated radial component instead
            d_scale = sp.Integer(k) * (sp.Rational(1, r2**2) - sp.Rational(1, r1**2))
            d_scale_msg = f"The radial component ${_coef(k)}r^{{-2}}$ was evaluated at the endpoints and subtracted without being integrated first."
        else:
            d_scale = sp.simplify(sp.Integer(k) * (sp.Integer(r1)**(2 - p) - sp.Integer(r2)**(2 - p)))
            d_scale_msg = f"The factor $1/{p - 2}$ from integrating $r^{{{1 - p}}}$ was omitted."

        wrong = [
            (-ans, "orientation",
             "The endpoint values were subtracted in reverse order, giving $\\varphi(A) - \\varphi(B)$."),
            (d_wrong_exp, "formula",
             rf"Integrating $r^{{-{p}}}$ instead of $r^{{{1 - p}}}$ treats $\mathbf r = \langle x, y, z \rangle$ as a unit vector, but its length is $r$."),
            (d_scale, "calculation", d_scale_msg),
            (sp.simplify(phi_r(r2)), "formula",
             "Only $\\varphi(B)$ was evaluated, omitting $-\\varphi(A)$."),
        ]
        if _expr_distinct([ans, *[w[0] for w in wrong]]):
            break

    r2_expr = X**2 + Y**2 + Z**2
    F_vec = [k * X / r2_expr**sp.Rational(p, 2),
             k * Y / r2_expr**sp.Rational(p, 2),
             k * Z / r2_expr**sp.Rational(p, 2)]
    r_seg = [A[0] + (B[0] - A[0]) * T,
             A[1] + (B[1] - A[1]) * T,
             A[2] + (B[2] - A[2]) * T]
    # Independent check: direct numerical line integral along straight segment avoiding origin
    chk = float(_num_line_3d(F_vec, r_seg, 0, 1))

    exp_tex = {3: "3/2", 4: "2", 5: "5/2"}[p]
    denom_str = "(x^2 + y^2 + z^2)^{" + exp_tex + "}"
    field_tex = rf"{_signed_frac(k, denom_str)}\langle x, y, z \rangle"
    pot_exp = 2 - p
    pot_tex = rf"{_coef(sp.Rational(k, 2 - p))} r^{{{pot_exp}}}"
    return Q(
        stem=(
            rf"Let $\mathbf F(x,y,z) = {field_tex}$ on $\mathbb R^3 \setminus \{{(0,0,0)\}}$, and let $C$ be any"
            rf" smooth curve in $\mathbb R^3 \setminus \{{(0,0,0)\}}$ from $A{A}$ to $B{B}$."
            r" Find $\int_C \mathbf F \cdot d\mathbf r$."
        ),
        answer=ans,
        distractors=wrong,
        solution=[
            rf"Write $\mathbf r = \langle x, y, z \rangle$ and $r = \sqrt{{x^2 + y^2 + z^2}}$, so $\nabla r = \frac{{\mathbf r}}{{r}}$ and $\mathbf F = {_coef(k)} r^{{-{p}}} \mathbf r = {_coef(k)} r^{{{1 - p}}} \nabla r$.",
            rf"Integrating in $r$ gives a global potential on $\mathbb R^3 \setminus \{{(0,0,0)\}}$: $\varphi(r) = {pot_tex}$.",
            rf"The distances from the origin are $r_A = {r1}$ and $r_B = {r2}$, so $\int_C \mathbf F \cdot d\mathbf r = \varphi({r2}) - \varphi({r1}) = {tex(ans)}$.",
        ],
        idea=r"Every radial field $h(r)\mathbf r$ on $\mathbb R^3 \setminus \{\mathbf 0\}$ is conservative with potential $\varphi(r) = \int r\,h(r)\,dr$, so work depends only on the initial and final distances from the origin.",
        hints=[
            r"Express $\mathbf F$ in terms of $r = \sqrt{x^2 + y^2 + z^2}$ and look for a radial potential $\varphi(r)$.",
            r"Use the chain rule $\nabla(\varphi(r)) = \varphi'(r)\,\frac{\mathbf r}{r}$ to match $\varphi'(r)$, then apply FTLI.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 15. Conservative test (Level 5, counterexample, conceptual) — Domain topology
# ---------------------------------------------------------------------------
@family("vec_conservative.domain_topology", ["conservative-test", "ftli"], 5, "counterexample", 105,
        "Conservative fields on punctured and restricted domains")
def domain_topology(rng):
    centers = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (2, -1), (-2, 1)]
    while True:
        variant = rng.randrange(2)
        c = nz(rng, -4, 4)
        a, b = rng.choice(centers)
        r2 = (X - a)**2 + (Y - b)**2
        dx, dy = X - a, Y - b

        r2_tex = tex(r2)
        dom_punct = rf"\mathbb R^2 \setminus \{{({a}, {b})\}}"
        dom_half = rf"\{{(x,y) : x > {a}\}}"
        pot_inv2 = _signed_frac(-c, f"2({r2_tex})")
        pot_ln = rf"{_coef(sp.Rational(c, 2))}\ln({r2_tex})"

        if variant == 0:
            entries = [
                ([-c * dy / r2, c * dx / r2], "punctured",
                 rf"$\mathbf F = {vec([-c * dy / r2, c * dx / r2])}$ on $D = {dom_punct}$.",
                 None, None),
                ([c * dx / r2, c * dy / r2], "punctured",
                 rf"$\mathbf F = {vec([c * dx / r2, c * dy / r2])}$ on $D = {dom_punct}$.",
                 "region",
                 rf"Despite the hole, this radial field has the global potential ${pot_ln}$ on $D$."),
                ([-c * dy / r2, c * dx / r2], "halfplane",
                 rf"$\mathbf F = {vec([-c * dy / r2, c * dx / r2])}$ on $D = {dom_half}$.",
                 "region",
                 rf"The half-plane $x > {a}$ is simply connected, so $f_y = g_x$ makes this field conservative there."),
                ([c * dx / r2**2, c * dy / r2**2], "punctured",
                 rf"$\mathbf F = {vec([c * dx / r2**2, c * dy / r2**2])}$ on $D = {dom_punct}$.",
                 "region",
                 rf"Despite the hole, this radial field has the global potential ${pot_inv2}$ on $D$."),
                ([2 * c * dx * dy, c * dx**2], "R2",
                 rf"$\mathbf F = {vec([2 * c * dx * dy, c * dx**2])}$ on $D = \mathbb R^2$.",
                 "concept",
                 rf"This polynomial field is defined on all of $\mathbb R^2$ and has potential ${tex(c * dx**2 * dy)}$."),
            ]
            stem = rf"Let $P = ({a}, {b})$. Each vector field below satisfies $f_y = g_x$ on its stated domain $D$. Which vector field is not conservative on $D$?"
            sol = [
                rf"On a simply connected domain ($x > {a}$ or $\mathbb R^2$), $f_y = g_x$ guarantees a field is conservative.",
                rf"On the punctured plane $\mathbb R^2 \setminus \{{P\}}$, the two radial fields still have explicit potentials, ${pot_ln}$ and ${pot_inv2}$, so they are conservative.",
                rf"The vortex field {entries[0][2].rstrip('.')} has circulation ${tex(2 * c * sp.pi)} \ne 0$ around any counterclockwise circle centered at $P$, so it is not conservative on $D$.",
            ]
        else:
            q_pow = rng.choice([1, 2])
            pot_desc = pot_ln if q_pow == 1 else pot_inv2
            entries = [
                ([c * dx / r2**q_pow, c * dy / r2**q_pow], "punctured",
                 rf"$\mathbf F = {vec([c * dx / r2**q_pow, c * dy / r2**q_pow])}$",
                 None, None),
                ([-c * dy / r2, c * dx / r2], "punctured",
                 rf"$\mathbf F = {vec([-c * dy / r2, c * dx / r2])}$",
                 "theorem",
                 "Although $f_y = g_x$ on $D$, this vortex field has nonzero circulation around the hole."),
                ([c * dy / r2, -c * dx / r2], "punctured",
                 rf"$\mathbf F = {vec([c * dy / r2, -c * dx / r2])}$",
                 "sign",
                 "Reversing the sign of the vortex field still gives nonzero circulation around the hole."),
                ([-c * dy, c * dx], "punctured",
                 rf"$\mathbf F = {vec([-c * dy, c * dx])}$",
                 "concept",
                 rf"Here $f_y = {-c} \ne {c} = g_x$, so the field is not conservative anywhere."),
                ([c * dx / r2, -c * dy / r2], "punctured",
                 rf"$\mathbf F = {vec([c * dx / r2, -c * dy / r2])}$",
                 "formula",
                 r"The opposite signs on the two components make $f_y \ne g_x$ on $D$."),
            ]
            stem = rf"Each vector field below is defined on the punctured plane $D = {dom_punct}$ (which is not simply connected). Which vector field is conservative on $D$?"
            sol = [
                r"A hole in $D$ means $f_y = g_x$ is not sufficient by itself, but a field can still be conservative on $D$ if it has a global potential on $D$.",
                rf"The radial field {entries[0][2]} has the explicit potential $\varphi(x,y) = {pot_desc}$ on all of $D$, so it is conservative on $D$.",
                r"The two vortex fields have nonzero circulation around the hole, and the other two options fail $f_y = g_x$.",
            ]

        opts = [e[2] for e in entries]
        if not _str_distinct(opts):
            continue

        def make_check(ent_list, var_id, cx, cy):
            def check():
                out = []
                for F_c, dom, _, _, _ in ent_list:
                    fy_eq_gx = sp.simplify(sp.diff(F_c[0], Y) - sp.diff(F_c[1], X)) == 0
                    if dom == "punctured":
                        loop = [cx + sp.cos(T), cy + sp.sin(T)]
                    elif dom == "halfplane":
                        loop = [cx + 2 + sp.Rational(1, 2) * sp.cos(T), cy + sp.Rational(1, 2) * sp.sin(T)]
                    else:
                        loop = [cx + 1 + sp.Rational(1, 2) * sp.cos(T), cy + sp.Rational(1, 2) * sp.sin(T)]
                    circ = _num_line_2d(F_c, loop, 0, 2 * sp.pi)
                    is_cons = fy_eq_gx and abs(circ) < 1e-6
                    out.append((not is_cons) if var_id == 0 else is_cons)
                return out
            return check

        chk = make_check(entries, variant, a, b)
        if chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(entries[i][2], entries[i][3], entries[i][4]) for i in range(1, 5)],
        solution=sol,
        idea=r"A hole in the domain prevents the cross-partials theorem from guaranteeing conservativeness, but it does not forbid a field from being conservative: radial fields have global potentials even on a punctured plane.",
        hints=[
            r"Test both $f_y = g_x$ and whether a global potential exists on the given domain $D$.",
            r"When $D$ has a hole, compute the circulation around one circle centered at the hole, or look for a potential that depends only on the distance to the hole.",
        ],
        check=chk,
    )
