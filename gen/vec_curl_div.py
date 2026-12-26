"""Question families for divergence, curl, and curl-divergence identities (Briggs 3rd ed, Section 17.5)."""
import mpmath as mp
import sympy as sp
from gen.core import Q, family, nz, tex, vec

x, y, z = sp.symbols("x y z")


# ---------------------------------------------------------------------------
# Independent numerical verification helpers (geometric flux & circulation)
# ---------------------------------------------------------------------------

def _eval_mp(expr, env):
    """Evaluate a sympy expression at high precision in mpmath."""
    if isinstance(expr, sp.Integer):
        return mp.mpf(int(expr))
    if isinstance(expr, sp.Rational):
        return mp.mpf(int(expr.p)) / mp.mpf(int(expr.q))
    if isinstance(expr, sp.Float):
        return mp.mpf(str(expr))
    if isinstance(expr, (int, float)):
        return mp.mpf(expr)
    if isinstance(expr, sp.Symbol):
        return env[expr]
    if expr is sp.pi:
        return mp.pi
    if expr is sp.E:
        return mp.e
    if isinstance(expr, sp.Add):
        s = mp.mpf(0)
        for a in expr.args:
            s += _eval_mp(a, env)
        return s
    if isinstance(expr, sp.Mul):
        p = mp.mpf(1)
        for a in expr.args:
            p *= _eval_mp(a, env)
        return p
    if isinstance(expr, sp.Pow):
        b = _eval_mp(expr.args[0], env)
        ex = expr.args[1]
        if isinstance(ex, sp.Integer):
            return b ** int(ex)
        return b ** _eval_mp(ex, env)
    if expr.func is sp.Abs:
        return abs(_eval_mp(expr.args[0], env))
    fn = getattr(mp, expr.func.__name__, None)
    if fn is not None and len(expr.args) == 1:
        return fn(_eval_mp(expr.args[0], env))
    return mp.mpf(str(sp.N(expr.subs(env), 30)))


def _eval_field_mp(F, px, py, pz):
    env = {x: px, y: py, z: pz}
    return (_eval_mp(F[0], env), _eval_mp(F[1], env), _eval_mp(F[2], env))


def _num_div(F, pt):
    """Divergence at pt via outward flux per unit volume over a tiny sphere (Divergence Theorem)."""
    F = tuple(sp.sympify(c) for c in F)
    with mp.workdps(30):
        px, py, pz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in pt)
        r = mp.mpf("1e-8")
        s = mp.mpf(1) / mp.sqrt(3)
        total = mp.mpf(0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    nx, ny, nz_ = sx * s, sy * s, sz * s
                    fx, fy, fz = _eval_field_mp(F, px + r * nx, py + r * ny, pz + r * nz_)
                    total += fx * nx + fy * ny + fz * nz_
        return float(mp.mpf(3) * total / (mp.mpf(8) * r))


def _num_curl(F, pt):
    """Curl at pt via circulation per unit area around three tiny orthogonal circles (Stokes' Theorem)."""
    F = tuple(sp.sympify(c) for c in F)
    with mp.workdps(30):
        px, py, pz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in pt)
        r = mp.mpf("1e-8")
        angles = [k * mp.pi / 4 for k in range(8)]
        cs = [(mp.cos(t), mp.sin(t)) for t in angles]
        sx_sum = mp.mpf(0)
        sy_sum = mp.mpf(0)
        sz_sum = mp.mpf(0)
        for c, s in cs:
            # x-component: circle in yz-plane, tangent (0, -sin, cos)
            _, gy, hz = _eval_field_mp(F, px, py + r * c, pz + r * s)
            sx_sum += -gy * s + hz * c
            # y-component: circle in zx-plane, tangent (cos, 0, -sin)
            fx, _, hz2 = _eval_field_mp(F, px + r * s, py, pz + r * c)
            sy_sum += fx * c - hz2 * s
            # z-component: circle in xy-plane, tangent (-sin, cos, 0)
            fx2, gy2, _ = _eval_field_mp(F, px + r * c, py + r * s, pz)
            sz_sum += -fx2 * s + gy2 * c
        scale = mp.mpf(1) / (mp.mpf(4) * r)
        return (float(sx_sum * scale), float(sy_sum * scale), float(sz_sum * scale))


def _num_circ_circle(F, center, u, v, radius, n=64):
    """Numerical circulation integral of F around circle center + radius*(cos(t)*u + sin(t)*v)."""
    F = tuple(sp.sympify(c) for c in F)
    with mp.workdps(30):
        cx, cy, cz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in center)
        ux, uy, uz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in u)
        vx, vy, vz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in v)
        rad = mp.mpf(str(radius))
        total = mp.mpf(0)
        for k in range(n):
            t = 2 * mp.pi * k / n
            ct, st = mp.cos(t), mp.sin(t)
            px = cx + rad * (ct * ux + st * vx)
            py = cy + rad * (ct * uy + st * vy)
            pz = cz + rad * (ct * uz + st * vz)
            tx = rad * (-st * ux + ct * vx)
            ty = rad * (-st * uy + ct * vy)
            tz = rad * (-st * uz + ct * vz)
            fx, fy, fz = _eval_field_mp(F, px, py, pz)
            total += fx * tx + fy * ty + fz * tz
        return float(2 * mp.pi * total / n)


def _sym_div(F):
    return sp.simplify(sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z))


def _sym_curl(F):
    return (
        sp.simplify(sp.diff(F[2], y) - sp.diff(F[1], z)),
        sp.simplify(sp.diff(F[0], z) - sp.diff(F[2], x)),
        sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y)),
    )


def _sym_grad(phi):
    return (sp.diff(phi, x), sp.diff(phi, y), sp.diff(phi, z))


def _pt_str(P):
    return rf"({tex(P[0])}, {tex(P[1])}, {tex(P[2])})"


def _eval_field_float(F, pt):
    with mp.workdps(30):
        px, py, pz = (mp.mpf(str(sp.N(sp.sympify(c), 30))) for c in pt)
        vals = _eval_field_mp(tuple(sp.sympify(c) for c in F), px, py, pz)
        return tuple(float(v) for v in vals)


def _eval_scalar_float(expr, pt):
    with mp.workdps(30):
        env = {x: mp.mpf(str(pt[0])), y: mp.mpf(str(pt[1])), z: mp.mpf(str(pt[2]))}
        return float(_eval_mp(sp.sympify(expr), env))


# ---------------------------------------------------------------------------
# 1. Divergence at a point (Level 1, compute, divergence)
# ---------------------------------------------------------------------------

@family("vec_curl_div.div_at_point", ["divergence", "partials"], 1, "compute", 60, "Divergence at a point")
def div_at_point(rng):
    while True:
        tpl = rng.choice([0, 1, 2])
        a, b, c = (nz(rng, -3, 3) for _ in range(3))
        d, e, m = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            P = tuple(rng.choice([-2, -1, 1, 2]) for _ in range(3))
            F = (a * x**2 * y + d * z, b * x * y**2 + e * x, c * y * z**2 + m * x * y)
        elif tpl == 1:
            k = rng.choice([-2, -1, 1, 2])
            P = (0, rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2]))
            F = (a * sp.exp(k * x) + d * y, b * y**2 * z + e * x, c * x * z + m * z**2)
        else:
            k = rng.choice([1, 2, 3])
            P = (rng.choice([-2, -1, 1, 2]), 0, rng.choice([-2, -1, 1, 2]))
            F = (a * x**2 + d * y * z, b * sp.sin(k * y) + e * x * z, c * x * y + m * z**2)

        sub = {x: P[0], y: P[1], z: P[2]}
        fx_e, gy_e, hz_e = sp.diff(F[0], x), sp.diff(F[1], y), sp.diff(F[2], z)
        fx_v, gy_v, hz_v = (sp.simplify(expr.subs(sub)) for expr in (fx_e, gy_e, hz_e))
        ans = sp.simplify(fx_v + gy_v + hz_v)
        w_sign = sp.simplify(fx_v - gy_v + hz_v)
        w_cross = sp.simplify((sp.diff(F[0], y) + sp.diff(F[1], z) + sp.diff(F[2], x)).subs(sub))
        w_nodiff = sp.simplify((F[0] + F[1] + F[2]).subs(sub))
        w_drop = sp.simplify(fx_v + gy_v)
        opts = [ans, w_sign, w_cross, w_nodiff, w_drop]
        if fx_v != 0 and gy_v != 0 and hz_v != 0 and all(o.is_Integer for o in opts) and len(set(opts)) == 5:
            break

    return Q(
        stem=rf"Compute the divergence $\nabla\cdot\mathbf{{F}}$ of $\mathbf{{F}}(x,y,z)={vec(F)}$ at the point $P{_pt_str(P)}$.",
        answer=ans,
        distractors=[
            (w_sign, "sign", r"The middle partial derivative was subtracted instead of added, confusing divergence with a cross product."),
            (w_cross, "formula", r"Cross-partials $f_y+g_z+h_x$ were added instead of the matching partials $f_x+g_y+h_z$."),
            (w_nodiff, "concept", r"The components of $\mathbf{F}$ were added directly at $P$ without differentiating first."),
            (w_drop, "calculation", r"The third partial derivative $h_z(P)$ was omitted from the sum."),
        ],
        solution=[
            rf"Write $\mathbf{{F}}=\langle f,g,h\rangle$ and compute the matching partial derivatives: $f_x={tex(fx_e)}$, $g_y={tex(gy_e)}$, and $h_z={tex(hz_e)}$.",
            rf"Evaluate at $P{_pt_str(P)}$: $f_x(P)={tex(fx_v)}$, $g_y(P)={tex(gy_v)}$, and $h_z(P)={tex(hz_v)}$.",
            rf"Add them to get $(\nabla\cdot\mathbf{{F}})(P)={tex(fx_v)}+({tex(gy_v)})+({tex(hz_v)})={tex(ans)}$.",
        ],
        idea=r"The divergence of $\mathbf{F}=\langle f,g,h\rangle$ is the scalar $\nabla\cdot\mathbf{F}=f_x+g_y+h_z$, adding the partial derivative of each component with respect to its matching variable.",
        hints=[
            r"Divergence is a scalar sum: $\nabla\cdot\mathbf{F}=f_x+g_y+h_z$.",
            r"Differentiate the first component with respect to $x$, the second with respect to $y$, and the third with respect to $z$ before substituting $P$.",
        ],
        check=lambda F=F, P=P: _num_div(F, P),
    )


# ---------------------------------------------------------------------------
# 2. Curl at a point (Level 1, compute, curl)
# ---------------------------------------------------------------------------

@family("vec_curl_div.curl_at_point", ["curl", "cross-product", "partials"], 1, "compute", 90, "Curl at a point")
def curl_at_point(rng):
    while True:
        tpl = rng.choice([0, 1, 2])
        a, b, c = (nz(rng, -3, 3) for _ in range(3))
        d, e, m = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            p, q, r_ = (nz(rng, -2, 2) for _ in range(3))
            P = tuple(rng.choice([-2, -1, 1, 2]) for _ in range(3))
            F = (a * y * z + p * y**2 + d * x, b * x * z + q * z**2 + e * y, c * x * y + r_ * x**2 + m * z)
        elif tpl == 1:
            P = (0, rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2]))
            F = (a * y * sp.exp(x) + d * z, b * z * sp.exp(x) + e * y, c * y * z + m * sp.exp(x))
        else:
            P = (rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2]), 0)
            F = (a * y * sp.cos(z) + d * sp.sin(z), b * x + e * sp.sin(z), c * x * y + m * x)

        sub = {x: P[0], y: P[1], z: P[2]}
        hy = sp.simplify(sp.diff(F[2], y).subs(sub))
        gz = sp.simplify(sp.diff(F[1], z).subs(sub))
        fz = sp.simplify(sp.diff(F[0], z).subs(sub))
        hx = sp.simplify(sp.diff(F[2], x).subs(sub))
        gx = sp.simplify(sp.diff(F[1], x).subs(sub))
        fy = sp.simplify(sp.diff(F[0], y).subs(sub))
        fx = sp.simplify(sp.diff(F[0], x).subs(sub))
        gy = sp.simplify(sp.diff(F[1], y).subs(sub))
        hz = sp.simplify(sp.diff(F[2], z).subs(sub))

        cx, cy, cz = hy - gz, fz - hx, gx - fy
        ans = sp.Tuple(cx, cy, cz)
        w_j = sp.Tuple(cx, -cy, cz)
        w_neg = sp.Tuple(-cx, -cy, -cz)
        w_add = sp.Tuple(hy + gz, fz + hx, gx + fy)
        w_diag = sp.Tuple(fx, gy, hz)
        opts = [ans, w_j, w_neg, w_add, w_diag]
        if cy != 0 and (cx != 0 or cz != 0) and len(set(opts)) == 5:
            break

    curl_sym = _sym_curl(F)
    return Q(
        stem=rf"Compute $(\nabla\times\mathbf{{F}})(P)$ for $\mathbf{{F}}(x,y,z)={vec(F)}$ at the point $P{_pt_str(P)}$.",
        answer=tuple(ans),  # plain tuples print as vectors <...>, sp.Tuple prints as a point (...)
        distractors=[
            (tuple(w_j), "sign", r"The minus sign on the $\mathbf{j}$-component was forgotten, giving $h_x-f_z$ instead of $f_z-h_x$."),
            (tuple(w_neg), "orientation", r"Each difference was taken in the reverse order, negating the entire curl vector."),
            (tuple(w_add), "formula", r"The cross-partial derivatives were added instead of subtracted in each component."),
            (tuple(w_diag), "concept", r"Diagonal partials $\langle f_x,g_y,h_z\rangle$ were computed instead of the cross-partials of curl."),
        ],
        solution=[
            rf"Use $\nabla\times\mathbf{{F}}=\langle h_y-g_z,\; f_z-h_x,\; g_x-f_y\rangle$.",
            rf"Symbolically, $\nabla\times\mathbf{{F}}={vec(curl_sym)}$.",
            rf"Evaluating at $P{_pt_str(P)}$ gives $\langle {tex(hy)}-({tex(gz)}),\; {tex(fz)}-({tex(hx)}),\; {tex(gx)}-({tex(fy)})\rangle={vec(ans)}$.",
        ],
        idea=r"The curl of $\mathbf{F}=\langle f,g,h\rangle$ is $\langle h_y-g_z, f_z-h_x, g_x-f_y\rangle$. Watch the middle component carefully: it is $f_z-h_x$, not $h_x-f_z$.",
        hints=[
            r"Expand the symbolic $3\times 3$ determinant with rows $\mathbf{i},\mathbf{j},\mathbf{k}$, $\partial_x,\partial_y,\partial_z$, and $f,g,h$.",
            r"Remember the minus sign in front of the $\mathbf{j}$-cofactor: $-(h_x-f_z)=f_z-h_x$.",
        ],
        check=lambda F=F, P=P: sp.Tuple(*_num_curl(F, P)),
    )


# ---------------------------------------------------------------------------
# 3. Which expressions are defined (Level 1, invalid-use, curl-div-identities)
# ---------------------------------------------------------------------------

def _eval_typed_ast(ast):
    """Evaluate an operator AST strictly on concrete smooth sympy test fields, returning 'scalar', 'vector', or 'undefined'."""
    phi_t = x**2 * y * z
    F_t = (y * z**2, x**2 * z, x * y**2)
    G_t = (x**3, y * z, x * y)

    def go(node):
        if node == "phi":
            return ("scalar", phi_t)
        if node == "F":
            return ("vector", F_t)
        if node == "G":
            return ("vector", G_t)
        op = node[0]
        if op == "grad":
            t, val = go(node[1])
            if t != "scalar":
                return ("undefined", 0)
            return ("vector", _sym_grad(val))
        if op == "div":
            t, val = go(node[1])
            if t != "vector":
                return ("undefined", 0)
            return ("scalar", _sym_div(val))
        if op == "curl":
            t, val = go(node[1])
            if t != "vector":
                return ("undefined", 0)
            return ("vector", _sym_curl(val))
        if op == "dot":
            t1, v1 = go(node[1])
            t2, v2 = go(node[2])
            if t1 != "vector" or t2 != "vector":
                return ("undefined", 0)
            return ("scalar", sum(a * b for a, b in zip(v1, v2)))
        if op == "cross":
            t1, v1 = go(node[1])
            t2, v2 = go(node[2])
            if t1 != "vector" or t2 != "vector":
                return ("undefined", 0)
            return ("vector", (v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]))
        if op == "smul":
            t1, v1 = go(node[1])
            t2, v2 = go(node[2])
            if t1 != "scalar" or t2 != "vector":
                return ("undefined", 0)
            return ("vector", tuple(v1 * c for c in v2))
        return ("undefined", 0)

    return go(ast)[0]


@family("vec_curl_div.defined_expressions", ["curl-div-identities", "divergence", "curl", "gradient"], 1, "invalid-use", 50, "Which vector-calculus expressions are defined")
def defined_expressions(rng):
    s_sym, f_sym, g_sym = rng.choice([
        (r"\varphi", r"\mathbf{F}", r"\mathbf{G}"),
        (r"\psi", r"\mathbf{F}", r"\mathbf{G}"),
        (r"u", r"\mathbf{F}", r"\mathbf{G}"),
        (r"\varphi", r"\mathbf{P}", r"\mathbf{Q}"),
    ])

    valid_scalars = [
        (rf"$\nabla\cdot(\nabla {s_sym})$", ("div", ("grad", "phi")), "concept", rf"$\nabla {s_sym}$ is a vector field, so its divergence is a well-defined scalar field (the Laplacian)."),
        (rf"$\nabla\cdot(\nabla\times {f_sym})$", ("div", ("curl", "F")), "concept", rf"$\nabla\times {f_sym}$ is a vector field, so taking its divergence produces a well-defined scalar (namely $0$)."),
        (rf"$\nabla\cdot({s_sym}{f_sym})$", ("div", ("smul", "phi", "F")), "concept", rf"${s_sym}{f_sym}$ is a vector field, so its divergence is a well-defined scalar field."),
        (rf"$\nabla\cdot({f_sym}\times {g_sym})$", ("div", ("cross", "F", "G")), "concept", rf"${f_sym}\times {g_sym}$ is a vector field, so its divergence is a well-defined scalar field."),
        (rf"$(\nabla {s_sym})\cdot(\nabla\times {f_sym})$", ("dot", ("grad", "phi"), ("curl", "F")), "concept", rf"Both $\nabla {s_sym}$ and $\nabla\times {f_sym}$ are vector fields, so their dot product is a well-defined scalar field."),
        (rf"${f_sym}\cdot(\nabla\times {g_sym})$", ("dot", "F", ("curl", "G")), "concept", rf"Both ${f_sym}$ and $\nabla\times {g_sym}$ are vector fields, so their dot product is a well-defined scalar field."),
    ]
    valid_vectors = [
        (rf"$\nabla\times(\nabla {s_sym})$", ("curl", ("grad", "phi")), "concept", rf"$\nabla {s_sym}$ is a vector field, so its curl is a well-defined vector field (namely $\mathbf{{0}}$)."),
        (rf"$\nabla\times(\nabla\times {f_sym})$", ("curl", ("curl", "F")), "concept", rf"$\nabla\times {f_sym}$ is a vector field, so taking its curl again yields a well-defined vector field."),
        (rf"$\nabla(\nabla\cdot {f_sym})$", ("grad", ("div", "F")), "concept", rf"$\nabla\cdot {f_sym}$ is a scalar field, so its gradient is a well-defined vector field."),
        (rf"$\nabla\times({s_sym}{f_sym})$", ("curl", ("smul", "phi", "F")), "concept", rf"${s_sym}{f_sym}$ is a vector field, so its curl is a well-defined vector field."),
        (rf"$\nabla({f_sym}\cdot {g_sym})$", ("grad", ("dot", "F", "G")), "concept", rf"${f_sym}\cdot {g_sym}$ is a scalar field, so its gradient is a well-defined vector field."),
        (rf"$(\nabla\cdot {f_sym}){g_sym}$", ("smul", ("div", "F"), "G"), "concept", rf"$\nabla\cdot {f_sym}$ is a scalar, so multiplying it by the vector field ${g_sym}$ gives a well-defined vector field."),
    ]
    invalid_exprs = [
        (rf"$\nabla\times(\nabla\cdot {f_sym})$", ("curl", ("div", "F")), "formula", r"Divergence outputs a scalar, and curl can only be applied to a vector field."),
        (rf"$\nabla\cdot(\nabla\cdot {f_sym})$", ("div", ("div", "F")), "formula", r"Divergence outputs a scalar, so applying divergence a second time is undefined."),
        (rf"$\nabla(\nabla\times {f_sym})$", ("grad", ("curl", "F")), "concept", r"Curl outputs a vector field, whereas the gradient applies only to scalar functions."),
        (rf"$\nabla(\nabla {s_sym})$", ("grad", ("grad", "phi")), "concept", rf"The gradient $\nabla {s_sym}$ is a vector field, so the scalar gradient cannot be applied to it again."),
        (rf"$\nabla\times {s_sym}$", ("curl", "phi"), "concept", r"Curl requires a vector field input and cannot act on a scalar function."),
        (rf"$\nabla\cdot {s_sym}$", ("div", "phi"), "concept", r"Divergence requires a vector field input and cannot act on a scalar function."),
        (rf"$(\nabla\cdot {f_sym})\times {g_sym}$", ("cross", ("div", "F"), "G"), "concept", r"Divergence produces a scalar, whereas the cross product requires two vectors."),
        (rf"$(\nabla\cdot {f_sym})\cdot {g_sym}$", ("dot", ("div", "F"), "G"), "concept", r"Divergence produces a scalar, so it scales a vector rather than taking a dot product."),
        (rf"$\nabla({f_sym}\times {g_sym})$", ("grad", ("cross", "F", "G")), "concept", r"The cross product is a vector field, so the scalar gradient cannot act on it."),
        (rf"$\nabla\times({f_sym}\cdot {g_sym})$", ("curl", ("dot", "F", "G")), "formula", r"The dot product is a scalar field, so curl cannot be applied to it."),
    ]

    mode = rng.choice(["defined", "undefined", "scalar", "vector"])
    if mode == "defined":
        correct = rng.choice(valid_scalars + valid_vectors)
        wrongs = rng.sample(invalid_exprs, 4)
        ask = "Which of the following expressions is well-defined?"
        pred = lambda t: t in ("scalar", "vector")
        step2 = rf"For {correct[0]}: {correct[3]} Each of the other four applies an operation to the wrong type of input."
    elif mode == "undefined":
        correct = rng.choice(invalid_exprs)
        wrongs = rng.sample(valid_scalars, 2) + rng.sample(valid_vectors, 2)
        rng.shuffle(wrongs)
        ask = "Which of the following expressions is NOT defined?"
        pred = lambda t: t == "undefined"
        step2 = rf"{correct[0]} fails a type check: {correct[3]}"
    elif mode == "scalar":
        correct = rng.choice(valid_scalars)
        wrongs = rng.sample(valid_vectors, 2) + rng.sample(invalid_exprs, 2)
        rng.shuffle(wrongs)
        ask = "Which of the following expressions is well-defined and produces a scalar field?"
        pred = lambda t: t == "scalar"
        step2 = rf"For {correct[0]}: {correct[3]} Each of the other four is either undefined or a vector field."
    else:
        correct = rng.choice(valid_vectors)
        wrongs = rng.sample(valid_scalars, 2) + rng.sample(invalid_exprs, 2)
        rng.shuffle(wrongs)
        ask = "Which of the following expressions is well-defined and produces a vector field?"
        pred = lambda t: t == "vector"
        step2 = rf"For {correct[0]}: {correct[3]} Each of the other four is either undefined or a scalar field."

    asts = [correct[1]] + [w[1] for w in wrongs]
    distractors = []
    for text, ast, cat, reason in wrongs:
        if mode == "undefined":
            distractors.append((text, cat, reason))
        elif mode == "scalar" and _eval_typed_ast(ast) == "vector":
            distractors.append((text, "concept", r"This expression is well-defined, but its output is a vector field rather than a scalar field."))
        elif mode == "vector" and _eval_typed_ast(ast) == "scalar":
            distractors.append((text, "concept", r"This expression is well-defined, but its output is a scalar field rather than a vector field."))
        else:
            distractors.append((text, cat, reason))

    return Q(
        stem=(
            rf"Let ${s_sym}$ be a smooth scalar function and ${f_sym}, {g_sym}$ be smooth vector fields on $\mathbb{{R}}^3$. "
            rf"Here $\nabla$ denotes the gradient of a scalar function, $\nabla\cdot$ denotes divergence, and $\nabla\times$ denotes curl. {ask}"
        ),
        answer=correct[0],
        distractors=distractors,
        solution=[
            r"Track types from inside out: $\nabla(\text{scalar})\to\text{vector}$, $\nabla\cdot(\text{vector})\to\text{scalar}$, and $\nabla\times(\text{vector})\to\text{vector}$.",
            step2,
            rf"Therefore the correct choice is {correct[0]}.",
        ],
        idea=r"Gradient takes a scalar to a vector, divergence takes a vector to a scalar, and curl takes a vector to a vector. Checking input and output types from inside out catches every illegal combination.",
        hints=[
            r"Work from the innermost parentheses outward and label each intermediate result as scalar or vector.",
            r"Remember: $\nabla$ acts on scalars only, while $\nabla\cdot$ and $\nabla\times$ act on vector fields only.",
        ],
        check=lambda asts=asts, pred=pred: [pred(_eval_typed_ast(a)) for a in asts],
    )


# ---------------------------------------------------------------------------
# 4. Sources and sinks from divergence (Level 2, concept, divergence)
# ---------------------------------------------------------------------------

@family("vec_curl_div.source_sink", ["divergence", "vector-fields"], 2, "concept", 75, "Identifying sources and sinks from divergence")
def source_sink(rng):
    grid = [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
    while True:
        kind_word = rng.choice(["source", "sink"])
        want = 1 if kind_word == "source" else -1
        tpl = rng.choice([0, 1, 2])
        p, q, r_ = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            a, b, c = (nz(rng, -2, 2) for _ in range(3))
            F = (a * x**2 + p * y, b * y**2 + q * z, c * z**2 + r_ * x)
        elif tpl == 1:
            a, b, c = (nz(rng, -2, 2) for _ in range(3))
            F = (a * x * y + p * z, b * y * z + q * x, c * x * z + r_ * y)
        else:
            a = rng.choice([-1, 1])
            b = rng.choice([-1, 1])
            c = 2 * rng.choice([-1, 1])
            F = (a * x**2 * y + p * z, b * y**2 + q * x, c * z + r_ * y)

        fx_e, gy_e, hz_e = sp.diff(F[0], x), sp.diff(F[1], y), sp.diff(F[2], z)
        div_e = sp.simplify(fx_e + gy_e + hz_e)
        sign_e = sp.simplify(fx_e - gy_e + hz_e)
        sum_e = sp.simplify(F[0] + F[1] + F[2])

        pts = list(grid)
        rng.shuffle(pts)
        p_ans = p_opp = p_zero = p_nodiff = p_sign = None
        used = set()
        for pt in pts:
            sub = {x: pt[0], y: pt[1], z: pt[2]}
            dv = int(div_e.subs(sub))
            sv = int(sign_e.subs(sub))
            fv = int(sum_e.subs(sub))
            if p_ans is None and dv * want > 0:
                p_ans = pt
                used.add(pt)
            elif p_zero is None and dv == 0 and pt not in used and (pt != (0, 0, 0) or fv != 0):
                p_zero = pt
                used.add(pt)
            elif p_sign is None and dv * want < 0 and sv * want > 0 and pt not in used:
                p_sign = pt
                used.add(pt)
            elif p_nodiff is None and dv * want <= 0 and fv * want > 0 and pt not in used:
                p_nodiff = pt
                used.add(pt)
            elif p_opp is None and dv * want < 0 and pt not in used:
                p_opp = pt
                used.add(pt)
            if p_ans and p_opp and p_zero and p_nodiff and p_sign:
                break
        if p_ans and p_opp and p_zero and p_nodiff and p_sign:
            break

    cand_pts = [p_ans, p_opp, p_zero, p_nodiff, p_sign]
    opts = [rf"${_pt_str(pt)}$" for pt in cand_pts]
    ans_div = int(div_e.subs({x: p_ans[0], y: p_ans[1], z: p_ans[2]}))
    other_vals = ", ".join(
        rf"${int(div_e.subs({x: pt[0], y: pt[1], z: pt[2]}))}$ at ${_pt_str(pt)}$" for pt in cand_pts[1:]
    )
    opp_word = "sink" if kind_word == "source" else "source"
    ineq = ">" if kind_word == "source" else "<"
    opp_ineq = "<" if kind_word == "source" else ">"

    return Q(
        stem=rf"A fluid moves in $\mathbb{{R}}^3$ with velocity field $\mathbf{{F}}(x,y,z)={vec(F)}$. At which of the following points does the flow have a {kind_word}?",
        answer=opts[0],
        distractors=[
            (opts[1], "sign", rf"At this point $\nabla\cdot\mathbf{{F}}{opp_ineq}0$, which is a {opp_word} rather than a {kind_word}."),
            (opts[2], "concept", r"At this point $\nabla\cdot\mathbf{F}=0$, so the point is neither a source nor a sink."),
            (opts[3], "formula", rf"The sum of the components $f+g+h$ has the desired sign here, but the divergence $\nabla\cdot\mathbf{{F}}$ does not."),
            (opts[4], "sign", rf"Using $f_x-g_y+h_z$ gives the desired sign here, but the true divergence $f_x+g_y+h_z$ does not."),
        ],
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}}=f_x+g_y+h_z={tex(div_e)}$.",
            rf"A {kind_word} occurs where $\nabla\cdot\mathbf{{F}}{ineq}0$.",
            rf"At ${_pt_str(p_ans)}$, $\nabla\cdot\mathbf{{F}}={ans_div}{ineq}0$. At the other listed points the divergence is {other_vals}, and none of these values is ${ineq}0$. The answer is {opts[0]}.",
        ],
        idea=r"Divergence measures net outward flow per unit volume: $\nabla\cdot\mathbf{F}>0$ indicates a source (outflow), $\nabla\cdot\mathbf{F}<0$ indicates a sink (inflow), and $\nabla\cdot\mathbf{F}=0$ means neither.",
        hints=[
            r"First compute the scalar function $\nabla\cdot\mathbf{F}=f_x+g_y+h_z$.",
            r"Recall that positive divergence corresponds to a source and negative divergence corresponds to a sink.",
        ],
        check=lambda F=F, pts=cand_pts, want=want: [(_num_div(F, pt) * want) > 1e-6 for pt in pts],
    )


# ---------------------------------------------------------------------------
# 5. Symbolic curl of a vector field (Level 2, compute, curl)
# ---------------------------------------------------------------------------

@family("vec_curl_div.curl_formula", ["curl", "partials"], 2, "compute", 95, "Symbolic curl of a vector field")
def curl_formula(rng):
    test_pts = [(1.3, -0.7, 0.9), (-0.8, 1.2, 0.5)]
    while True:
        tpl = rng.choice([0, 1, 2])
        a, b, c = (nz(rng, -3, 3) for _ in range(3))
        p, q, r_ = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            F = (a * y * z + p * x**2, b * x * z + q * y**2, c * x * y + r_ * z**2)
        elif tpl == 1:
            F = (a * x * y**2 + p * z, b * y * z**2 + q * x, c * z * x**2 + r_ * y)
        else:
            F = (a * y * sp.exp(z) + p * x, b * x * sp.cos(z) + q * y, c * x * y + r_ * z)

        hy, gz = sp.diff(F[2], y), sp.diff(F[1], z)
        fz, hx = sp.diff(F[0], z), sp.diff(F[2], x)
        gx, fy = sp.diff(F[1], x), sp.diff(F[0], y)
        fx, gy, hz = sp.diff(F[0], x), sp.diff(F[1], y), sp.diff(F[2], z)

        c_true = (sp.simplify(hy - gz), sp.simplify(fz - hx), sp.simplify(gx - fy))
        c_j = (sp.simplify(hy - gz), sp.simplify(hx - fz), sp.simplify(gx - fy))
        c_neg = (sp.simplify(gz - hy), sp.simplify(hx - fz), sp.simplify(fy - gx))
        c_add = (sp.simplify(hy + gz), sp.simplify(fz + hx), sp.simplify(gx + fy))
        c_diag = (sp.simplify(fx), sp.simplify(gy), sp.simplify(hz))
        cands = [c_true, c_j, c_neg, c_add, c_diag]
        opts = [rf"${vec(fld)}$" for fld in cands]

        if len(set(opts)) != 5 or c_true[1] == 0:
            continue
        # Ensure all 5 fields are numerically distinct at test_pts
        vals = [tuple(_eval_field_float(fld, pt) for pt in test_pts) for fld in cands]
        distinct = True
        for i in range(5):
            for j in range(i):
                diff = max(abs(vals[i][k][m] - vals[j][k][m]) for k in range(2) for m in range(3))
                if diff < 1e-3:
                    distinct = False
        if distinct:
            break

    def check():
        targets = [_num_curl(F, pt) for pt in test_pts]
        out = []
        for fld in cands:
            ok = True
            for pt, targ in zip(test_pts, targets):
                got = _eval_field_float(fld, pt)
                if max(abs(got[m] - targ[m]) for m in range(3)) > 1e-6:
                    ok = False
            out.append(ok)
        return out

    return Q(
        stem=rf"Find the curl $\nabla\times\mathbf{{F}}$ of the vector field $\mathbf{{F}}(x,y,z)={vec(F)}$.",
        answer=opts[0],
        distractors=[
            (opts[1], "sign", r"The minus sign on the $\mathbf{j}$-component was omitted, producing $h_x-f_z$ instead of $f_z-h_x$."),
            (opts[2], "orientation", r"Every component was subtracted in the opposite order, giving $-\nabla\times\mathbf{F}$."),
            (opts[3], "formula", r"The cross-partials were added instead of subtracted in each component."),
            (opts[4], "concept", r"Diagonal partials $\langle f_x,g_y,h_z\rangle$ were assembled into a vector instead of computing the curl."),
        ],
        solution=[
            rf"With $\mathbf{{F}}=\langle f,g,h\rangle$, compute the cross-partials: $h_y={tex(hy)}$, $g_z={tex(gz)}$, $f_z={tex(fz)}$, $h_x={tex(hx)}$, $g_x={tex(gx)}$, and $f_y={tex(fy)}$.",
            rf"Substitute into $\nabla\times\mathbf{{F}}=\langle h_y-g_z,\; f_z-h_x,\; g_x-f_y\rangle$.",
            rf"Simplifying gives $\nabla\times\mathbf{{F}}={vec(c_true)}$.",
        ],
        idea=r"The curl of $\mathbf{F}=\langle f,g,h\rangle$ is the vector field $\langle h_y-g_z, f_z-h_x, g_x-f_y\rangle$; terms depending only on their own coordinate variable drop out.",
        hints=[
            r"Compute the six cross-partial derivatives $h_y, g_z, f_z, h_x, g_x, f_y$.",
            r"Check the middle component carefully: it is $f_z-h_x$, with $f_z$ first.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 6. Axis of maximum spin / right-hand rule for curl (Level 2, sign-orientation, curl)
# ---------------------------------------------------------------------------

@family("vec_curl_div.curl_rotation_sign", ["curl", "cross-product"], 2, "sign-orientation", 65, "Axis of maximum spin from the curl")
def curl_rotation_sign(rng):
    mode = rng.choice([0, 1])
    a, b, c = (nz(rng, -3, 3) for _ in range(3))
    r_vec = (x, y, z)

    def cross3(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])

    if mode == 0:
        axes = [
            (sp.Integer(1), sp.Integer(0), sp.Integer(0)),
            (sp.Integer(-1), sp.Integer(0), sp.Integer(0)),
            (sp.Integer(0), sp.Integer(1), sp.Integer(0)),
            (sp.Integer(0), sp.Integer(-1), sp.Integer(0)),
            (sp.Integer(0), sp.Integer(0), sp.Integer(1)),
            (sp.Integer(0), sp.Integer(0), sp.Integer(-1)),
        ]
        u0 = rng.choice(axes)
        m = rng.choice([1, 2, 3])
        rot = cross3(tuple(m * comp for comp in u0), r_vec)
        # Add an irrotational linear part for variety
        F = (sp.simplify(rot[0] + a * x), sp.simplify(rot[1] + b * y), sp.simplify(rot[2] + c * z))
        u_opp = tuple(-comp for comp in u0)
        others = [u for u in axes if u != u0 and u != u_opp]
        rng.shuffle(others)
        cands = [u0, u_opp, others[0], others[1], others[2]]
        reasons = [
            ("orientation", r"Reversing the axis gives maximum clockwise (negative) spin instead of counterclockwise right-hand-rule spin."),
            ("concept", r"This axis is perpendicular to $\nabla\times\mathbf{F}$, so the paddlewheel has zero spin rate around it."),
            ("concept", r"This axis lies in the plane of rotation rather than along $\nabla\times\mathbf{F}$, giving zero spin."),
            ("coordinates", r"This vector is orthogonal to the curl vector, so $(\nabla\times\mathbf{F})\cdot\mathbf{u}=0$."),
        ]
    else:
        planes = [
            ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (0, 1, 1)),
            ((1, -1, 0), (1, 1, 0), (-1, -1, 0), (0, 1, -1)),
            ((0, 1, 1), (0, 1, -1), (0, -1, 1), (1, 0, 1)),
            ((0, 1, -1), (0, 1, 1), (0, -1, -1), (1, 0, -1)),
            ((1, 0, 1), (1, 0, -1), (-1, 0, 1), (1, 1, 0)),
            ((1, 0, -1), (1, 0, 1), (-1, 0, -1), (1, -1, 0)),
        ]
        w, flip1, flip2, other_pl = rng.choice(planes)
        sgn = rng.choice([-1, 1])
        w = tuple(sgn * k for k in w)
        flip1 = tuple(sgn * k for k in flip1)
        flip2 = tuple(sgn * k for k in flip2)
        other_pl = tuple(sgn * k for k in other_pl)
        w_opp = tuple(-k for k in w)
        m = rng.choice([1, 2])
        rot = cross3(tuple(m * k for k in w), r_vec)
        F = (sp.simplify(rot[0] + a * x), sp.simplify(rot[1] + b * y), sp.simplify(rot[2] + c * z))
        s2 = sp.sqrt(2)
        cands = [tuple(sp.Integer(k) / s2 for k in v) for v in (w, w_opp, flip1, flip2, other_pl)]
        reasons = [
            ("orientation", r"This points opposite to $\nabla\times\mathbf{F}$, giving the most negative spin rate rather than the maximum positive spin."),
            ("sign", r"Flipping one component's sign produces a vector perpendicular to $\nabla\times\mathbf{F}$, giving zero spin."),
            ("sign", r"A sign error in the curl components gives an orthogonal axis with zero spin."),
            ("coordinates", r"This unit vector mixes the wrong coordinate pair and does not align with $\nabla\times\mathbf{F}$."),
        ]

    opts = [rf"${vec(u)}$" for u in cands]
    curl_v = _sym_curl(F)

    def check():
        cv = _num_curl(F, (0, 0, 0))
        norm_c = (cv[0]**2 + cv[1]**2 + cv[2]**2) ** 0.5
        if norm_c < 1e-6:
            return [False] * 5
        out = []
        for u in cands:
            uf = tuple(float(sp.N(comp, 20)) for comp in u)
            dot = cv[0] * uf[0] + cv[1] * uf[1] + cv[2] * uf[2]
            out.append(abs(dot - norm_c) < 1e-6)
        return out

    return Q(
        stem=(
            rf"A fluid moves with velocity field $\mathbf{{F}}(x,y,z)={vec(F)}$. "
            r"A tiny paddlewheel is placed at the origin with its axis pointing along a unit vector $\mathbf{u}$. "
            r"Along which unit vector $\mathbf{u}$ does the paddlewheel spin fastest in the positive (right-hand rule) sense?"
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            rf"Compute the curl: $\nabla\times\mathbf{{F}}={vec(curl_v)}$.",
            r"The positive spin rate around a unit axis $\mathbf{u}$ is proportional to $(\nabla\times\mathbf{F})\cdot\mathbf{u}$, which is maximized when $\mathbf{u}$ points in the same direction as $\nabla\times\mathbf{F}$.",
            rf"Normalizing $\nabla\times\mathbf{{F}}$ gives the unit vector {opts[0]}.",
        ],
        idea=r"At any point, the curl $\nabla\times\mathbf{F}$ points along the axis of maximum positive (right-hand rule) rotation, and its length measures the spin strength.",
        hints=[
            r"How is the spin rate of a paddlewheel around unit axis $\mathbf{u}$ related to $\nabla\times\mathbf{F}$?",
            r"Compute $\nabla\times\mathbf{F}$ and divide by its length to find the unit direction of maximum positive rotation.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. Find the error in a divergence calculation (Level 2, find-error, divergence)
# ---------------------------------------------------------------------------

@family("vec_curl_div.div_error", ["divergence", "partials"], 2, "find-error", 70, "Diagnosing an error in a divergence calculation")
def div_error(rng):
    pt_test = (1.3, -0.7, 1.1)
    while True:
        a, b, c = (nz(rng, -4, 4) for _ in range(3))
        d, e = (nz(rng, -3, 3) for _ in range(2))
        F = (a * x**2 * y + d * z, b * y**3 + e * x, c * x * z**2)
        fx, gy, hz = sp.diff(F[0], x), sp.diff(F[1], y), sp.diff(F[2], z)
        div_true = sp.simplify(fx + gy + hz)

        bug_vec = (fx, gy, hz)
        bug_sign = sp.simplify(fx - gy + hz)
        bug_cross = sp.simplify(sp.diff(F[0], y) + sp.diff(F[1], z) + sp.diff(F[2], x))
        bug_pow = sp.simplify(a * x * y + gy + hz)
        bug_nodiff = sp.simplify(F[0] + F[1] + F[2])

        scalar_vals = [_eval_scalar_float(expr, pt_test) for expr in (div_true, bug_sign, bug_cross, bug_pow, bug_nodiff)]
        ok = True
        for i in range(5):
            for j in range(i):
                if abs(scalar_vals[i] - scalar_vals[j]) < 1e-2:
                    ok = False
        if ok:
            break

    err_mode = rng.choice([0, 1, 2, 3, 4])
    if err_mode == 0:
        claimed_tex = vec(bug_vec)
        claimed_obj = bug_vec
    elif err_mode == 1:
        claimed_tex = tex(bug_sign)
        claimed_obj = bug_sign
    elif err_mode == 2:
        claimed_tex = tex(bug_cross)
        claimed_obj = bug_cross
    elif err_mode == 3:
        claimed_tex = tex(bug_pow)
        claimed_obj = bug_pow
    else:
        claimed_tex = tex(bug_nodiff)
        claimed_obj = bug_nodiff

    diagnoses = [
        "The student left the divergence as a vector instead of summing the three partial derivatives into a scalar.",
        r"The student subtracted the $y$-partial derivative instead of adding all three partial derivatives.",
        r"The student differentiated each component with respect to the wrong variable, computing $f_y+g_z+h_x$ instead of $f_x+g_y+h_z$.",
        r"The student dropped the power-rule factor of $2$ when differentiating the first component with respect to $x$.",
        r"The student added the components of $\mathbf{F}$ directly without differentiating them.",
    ]
    why_not = [
        ("misread", r"The student's answer is a scalar expression, not a vector, so this does not describe the error."),
        ("misread", r"The middle partial derivative was not subtracted with an alternating sign in the student's work."),
        ("misread", r"The student did not use the cyclic cross-partials $f_y+g_z+h_x$ here."),
        ("misread", r"The power-rule factor on $\partial f/\partial x$ was not the mistake made in the student's expression."),
        ("misread", r"The student did differentiate the components rather than summing $f+g+h$ directly."),
    ]
    # Note: if err_mode == 0 (student gave a vector), refine why_not[1..4] so every reason is accurate
    if err_mode == 0:
        why_not[1] = ("misread", r"All three components have the right signs; the error is returning a vector instead of summing them.")
        why_not[2] = ("misread", r"Each entry in the student's vector uses the matching variable ($f_x, g_y, h_z$), not cross-partials.")
        why_not[3] = ("misread", rf"The first entry ${tex(fx)}$ correctly includes the power-rule factor of $2$.")
        why_not[4] = ("misread", r"The student differentiated each component properly, but forgot to add them into a scalar.")

    order = [err_mode] + [i for i in range(5) if i != err_mode]
    distractors = [(diagnoses[i], why_not[i][0], why_not[i][1]) for i in order[1:]]

    def check():
        true_v = _num_div(F, pt_test)
        flags = [False] * 5
        if isinstance(claimed_obj, tuple):
            vals = [_eval_scalar_float(comp, pt_test) for comp in claimed_obj]
            flags[0] = abs(sum(vals) - true_v) < 1e-6
        else:
            cv = _eval_scalar_float(claimed_obj, pt_test)
            if abs(cv - true_v) > 1e-4:
                flags[1] = abs(cv - _eval_scalar_float(bug_sign, pt_test)) < 1e-6
                flags[2] = abs(cv - _eval_scalar_float(bug_cross, pt_test)) < 1e-6
                flags[3] = abs(cv - _eval_scalar_float(bug_pow, pt_test)) < 1e-6
                flags[4] = abs(cv - _eval_scalar_float(bug_nodiff, pt_test)) < 1e-6
        return [flags[i] for i in order]

    return Q(
        stem=(
            rf"A student attempts to compute $\nabla\cdot\mathbf{{F}}$ for $\mathbf{{F}}(x,y,z)={vec(F)}$ "
            rf"and obtains $\nabla\cdot\mathbf{{F}}={claimed_tex}$. Which statement accurately identifies the student's mistake?"
        ),
        answer=diagnoses[err_mode],
        distractors=distractors,
        solution=[
            rf"The true partial derivatives are $f_x={tex(fx)}$, $g_y={tex(gy)}$, and $h_z={tex(hz)}$.",
            rf"Adding them gives the true divergence $\nabla\cdot\mathbf{{F}}={tex(div_true)}$.",
            rf"Comparing with the student's result ${claimed_tex}$ shows the error: {diagnoses[err_mode]}",
        ],
        idea=r"Divergence is always the scalar sum $f_x+g_y+h_z$: never a vector, never alternating signs, and never cross-partials.",
        hints=[
            r"Compute the correct scalar divergence $\nabla\cdot\mathbf{F}=f_x+g_y+h_z$ on your own first.",
            r"Compare your result term by term with the student's expression to pinpoint the exact discrepancy.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Find parameter for incompressible field (Level 3, reverse, divergence)
# ---------------------------------------------------------------------------

@family("vec_curl_div.incompressible_param", ["divergence", "partials"], 3, "reverse", 80, "Parameter making a field incompressible")
def incompressible_param(rng):
    k = sp.Symbol("k")
    while True:
        tpl = rng.choice([0, 1, 2, 3])
        c1, c2, c3 = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            a, b = nz(rng, -4, 4), nz(rng, -4, 4)
            F = (a * x**2 * y + c1 * z, k * x * y**2 + c2 * x, 2 * b * x * y * z + c3 * y)
            ans = sp.Integer(-(a + b))
            eq = rf"k+({a})+({b})=0"
            wrongs = [
                (sp.Integer(a + b), "sign", rf"Forgot to negate when solving ${eq}$ for $k$."),
                (sp.Integer(-2 * (a + b)), "calculation", r"Forgot the power-rule factor of $2$ when differentiating $k x y^2$ with respect to $y$."),
                (sp.Integer(a - b), "algebra", rf"Moved the constant ${a}$ to the other side of ${eq}$ without changing its sign."),
                (sp.Integer(-(a + 2 * b)), "calculation", r"Omitted the power-rule factor of $2$ in both $f_x$ and $g_y$."),
            ]
        elif tpl == 1:
            a, b = nz(rng, -4, 4), nz(rng, -4, 4)
            F = (k * x**3 + c1 * y, 3 * a * x**2 * y + c2 * z, 3 * b * x**2 * z + c3 * y)
            ans = sp.Integer(-(a + b))
            eq = rf"k+({a})+({b})=0"
            wrongs = [
                (sp.Integer(a + b), "sign", rf"Forgot to negate when solving ${eq}$ for $k$."),
                (sp.Integer(-3 * (a + b)), "calculation", r"Dropped the factor of $3$ from differentiating $k x^3$."),
                (sp.Integer(a - b), "formula", r"Subtracted the middle partial derivative instead of adding in the divergence."),
                (sp.Integer(-(a + 3 * b)), "algebra", r"Divided only one of the known coefficients by $3$ when isolating $k$."),
            ]
        elif tpl == 2:
            m = rng.choice([2, 3])
            s = nz(rng, -3, 3)
            a = nz(rng, -5, 5)
            b = m * s - a
            if b == 0:
                continue
            F = (a * x * sp.exp(m * z) + c1 * y, b * y * sp.exp(m * z) + c2 * x, k * sp.exp(m * z) + c3 * x)
            ans = sp.Integer(-s)
            eq = rf"{m}k+({a})+({b})=0"
            wrongs = [
                (sp.Integer(s), "sign", rf"Forgot to negate when solving ${eq}$ for $k$."),
                (sp.Integer(-(a + b)), "calculation", rf"Forgot the chain-rule factor of ${m}$ when differentiating $k e^{{{m}z}}$ with respect to $z$."),
                (sp.Rational(b - a, m), "formula", r"Used $f_x-g_y+h_z=0$ instead of adding all three partial derivatives."),
                (sp.Integer(-m * (a + b)), "algebra", rf"Multiplied by ${m}$ instead of dividing by ${m}$ when solving for $k$."),
            ]
        else:
            m = rng.choice([2, 3])
            a, b = nz(rng, -3, 3), nz(rng, -4, 4)
            F = (a * sp.sin(m * x) * sp.cos(y) + c1 * z, k * sp.cos(m * x) * sp.sin(y) + c2 * x, b * z * sp.cos(m * x) * sp.cos(y) + c3 * y)
            ans = sp.Integer(-(m * a + b))
            eq = rf"k+({m * a})+({b})=0"
            wrongs = [
                (sp.Integer(m * a + b), "sign", r"Forgot to negate when solving the divergence equation for $k$."),
                (sp.Integer(-(a + b)), "calculation", rf"Dropped the chain-rule factor of ${m}$ when differentiating $\sin({m}x)$."),
                (sp.Integer(m * a - b), "sign", rf"Differentiated $\sin({m}x)$ as $-{m}\cos({m}x)$, flipping the sign of the first term."),
                (sp.Integer(b - m * a), "formula", r"Subtracted $h_z$ instead of adding it in $\nabla\cdot\mathbf{F}=0$, solving $f_x+g_y-h_z=0$."),
            ]

        all_vals = [ans] + [w[0] for w in wrongs]
        if ans != 0 and len({sp.nsimplify(v) for v in all_vals}) == 5:
            break

    div_expr = sp.factor(_sym_div(F))

    def check():
        p1 = (0.7, 0.5, 0.3)
        p2 = (1.1, 0.8, -0.4)
        F0 = tuple(comp.subs(k, 0) for comp in F)
        F1 = tuple(comp.subs(k, 1) for comp in F)
        d0 = _num_div(F0, p1)
        d1 = _num_div(F1, p1)
        k_val = -d0 / (d1 - d0)
        F_sol = tuple(comp.subs(k, sp.Float(k_val, 20)) for comp in F)
        if abs(_num_div(F_sol, p2)) > 1e-7:
            raise ValueError("Not incompressible at second point")
        return k_val

    return Q(
        stem=rf"Find the constant $k$ for which the vector field $\mathbf{{F}}(x,y,z)={vec(F)}$ is incompressible ($\nabla\cdot\mathbf{{F}}=0$ everywhere in $\mathbb{{R}}^3$).",
        answer=ans,
        distractors=wrongs,
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}}=f_x+g_y+h_z={tex(div_expr)}$.",
            rf"The factor containing $x,y,z$ is not identically $0$, so $\nabla\cdot\mathbf{{F}}=0$ everywhere on $\mathbb{{R}}^3$ only if the constant factor is $0$. This means ${eq}$.",
            rf"Solving for $k$ yields $k={tex(ans)}$.",
        ],
        idea=r"A vector field is incompressible (source-free) on $\mathbb{R}^3$ when $\nabla\cdot\mathbf{F}=0$ identically at every point, not merely at a single point.",
        hints=[
            r"Compute $f_x+g_y+h_z$ and factor out the common function of $x,y,z$.",
            r"Set the resulting coefficient involving $k$ equal to $0$ and solve for $k$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. Parameters making a field irrotational (Level 3, reverse, curl)
# ---------------------------------------------------------------------------

@family("vec_curl_div.irrotational_param", ["curl", "conservative-test"], 3, "reverse", 90, "Parameters making a field irrotational")
def irrotational_param(rng):
    a_s, b_s = sp.symbols("a b")
    while True:
        tpl = rng.choice([0, 1, 2])
        p, q, r_ = (nz(rng, -3, 3) for _ in range(3))
        if tpl == 0:
            F = (p * x * y**2 + q * z**2, a_s * x**2 * y + r_ * z, b_s * x * z + r_ * y)
            A, B = sp.Integer(p), sp.Integer(2 * q)
        elif tpl == 1:
            m = rng.choice([2, 3])
            F = (p * sp.exp(m * y) + q * z**2, a_s * x * sp.exp(m * y) + r_ * z, b_s * x * z + r_ * y)
            A, B = sp.Integer(m * p), sp.Integer(2 * q)
        else:
            m = rng.choice([2, 3])
            F = (p * sp.sin(m * y) + q * z**3, a_s * x * sp.cos(m * y) + r_ * z, b_s * x * z**2 + r_ * y)
            A, B = sp.Integer(m * p), sp.Integer(3 * q)

        ans = sp.Tuple(A, B)
        w1 = sp.Tuple(A, -B)
        w2 = sp.Tuple(-A, B)
        w3 = sp.Tuple(B, A)
        w4 = sp.Tuple(sp.Integer(p), sp.Integer(q))
        opts = [ans, w1, w2, w3, w4]
        if len(set(opts)) == 5:
            break

    curl_e = _sym_curl(F)

    def check():
        p1 = (0.7, 0.5, 0.9)
        p2 = (1.3, -0.6, 0.4)
        F00 = tuple(comp.subs({a_s: 0, b_s: 0}) for comp in F)
        F10 = tuple(comp.subs({a_s: 1, b_s: 0}) for comp in F)
        F01 = tuple(comp.subs({a_s: 0, b_s: 1}) for comp in F)
        c00 = _num_curl(F00, p1)
        c10 = _num_curl(F10, p1)
        c01 = _num_curl(F01, p1)
        da = [c10[i] - c00[i] for i in range(3)]
        db = [c01[i] - c00[i] for i in range(3)]
        # Solve 2x2 normal equations (A^T A)[a, b]^T = -A^T c00
        g11 = sum(da[i] * da[i] for i in range(3))
        g12 = sum(da[i] * db[i] for i in range(3))
        g22 = sum(db[i] * db[i] for i in range(3))
        rhs1 = -sum(da[i] * c00[i] for i in range(3))
        rhs2 = -sum(db[i] * c00[i] for i in range(3))
        det = g11 * g22 - g12 * g12
        a_sol = (g22 * rhs1 - g12 * rhs2) / det
        b_sol = (-g12 * rhs1 + g11 * rhs2) / det
        F_sol = tuple(comp.subs({a_s: sp.Float(a_sol, 20), b_s: sp.Float(b_sol, 20)}) for comp in F)
        if max(abs(v) for v in _num_curl(F_sol, p2)) > 1e-7:
            raise ValueError("Not irrotational at second point")
        return sp.Tuple(a_sol, b_sol)

    return Q(
        stem=rf"Find the ordered pair $(a,b)$ of constants for which the vector field $\mathbf{{F}}(x,y,z)={vec(F)}$ is irrotational ($\nabla\times\mathbf{{F}}=\mathbf{{0}}$ everywhere in $\mathbb{{R}}^3$).",
        answer=ans,
        distractors=[
            (w1, "sign", r"Set $f_z+h_x=0$ instead of $f_z-h_x=0$, flipping the sign of $b$."),
            (w2, "sign", r"Set $g_x+f_y=0$ instead of $g_x-f_y=0$, flipping the sign of $a$."),
            (w3, "misread", r"Swapped the values of $a$ and $b$ in the ordered pair $(a,b)$."),
            (w4, "calculation", r"Equated the original coefficients directly without accounting for the power-rule or chain-rule factors from differentiating."),
        ],
        solution=[
            rf"Compute the curl: $\nabla\times\mathbf{{F}}={vec(curl_e)}$.",
            r"Setting each component identically equal to $0$ on $\mathbb{R}^3$ gives two equations: $f_z=h_x$ and $g_x=f_y$.",
            rf"Solving yields $a={tex(A)}$ and $b={tex(B)}$, so $(a,b)=({tex(A)}, {tex(B)})$.",
        ],
        idea=r"A smooth field is irrotational ($\nabla\times\mathbf{F}=\mathbf{0}$) exactly when all three pairs of cross-partials match: $h_y=g_z$, $f_z=h_x$, and $g_x=f_y$.",
        hints=[
            r"Compute all three components of $\nabla\times\mathbf{F}=\langle h_y-g_z, f_z-h_x, g_x-f_y\rangle$.",
            r"Each component must vanish identically for all $(x,y,z)$, which fixes $a$ and $b$ independently.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 10. Can this field be a curl? (Level 3, counterexample, curl-div-identities)
# ---------------------------------------------------------------------------

@family("vec_curl_div.can_be_curl", ["curl-div-identities", "divergence", "curl"], 3, "counterexample", 80, "Testing whether a vector field can be a curl")
def can_be_curl(rng):
    test_pts = [(1.1, -0.7, 0.9), (-0.6, 1.3, 0.5), (0.8, 0.4, -1.2)]

    def make_div_free(variant):
        a, b, c = (nz(rng, -3, 3) for _ in range(3))
        if variant == 0:
            G = (a * y * z**2, b * x**2 * z, c * x * y**2)
        elif variant == 1:
            G = (a * y**2 + b * z, c * z**2, a * x**2 - c * y)
        elif variant == 2:
            G = (a * sp.sin(y), b * x * z, c * sp.exp(x))
        else:
            G = (a * x * y, b * y * z, c * x * z + a * y**2)
        return _sym_curl(G), G

    mode = rng.choice(["can", "cannot"])
    while True:
        a, b, c = (nz(rng, -3, 3) for _ in range(3))
        p, q, r_ = (nz(rng, -3, 3) for _ in range(3))
        if a + b + c == 0 or a + c == 0:
            continue

        if mode == "can":
            v_idx = rng.choice([0, 1, 2, 3])
            f_ok, g_pot = make_div_free(v_idx)
            if all(comp == 0 for comp in _sym_curl(f_ok)):
                continue
            f_cons = (a * x + p * y, p * x + b * y, c * z)  # curl = 0, div = a+b+c != 0
            f_sign = (a * x + p * z, (a + c) * y, c * z + q * x)  # fx - gy + hz = 0, div = 2(a+c) != 0
            f_orig = (a * x**2 + p * y, b * y**2 + q * z, c * z**2 + r_ * x)  # div(0) = 0, not identically 0
            f_cross = (a * x + p * y, b * y - p * z, c * z)  # fy + gz + hx = 0, div = a+b+c != 0
            cands = [f_ok, f_cons, f_sign, f_orig, f_cross]
            reasons = [
                ("concept", r"This field has zero curl (it is conservative), not zero divergence; a curl must satisfy $\nabla\cdot\mathbf{F}=0$."),
                ("sign", r"Here $f_x-g_y+h_z=0$, but the true divergence $f_x+g_y+h_z$ is nonzero, so it cannot be a curl."),
                ("misread", r"Its divergence vanishes at the origin, but $\nabla\cdot\mathbf{F}$ must vanish everywhere on $\mathbb{R}^3$."),
                ("formula", r"Its cross-partials sum to $0$, but its divergence $f_x+g_y+h_z$ is nonzero."),
            ]
        else:
            f_bad = rng.choice([
                (a * x + p * y, p * x + b * y, c * z),
                (a * x**2 + p * z, b * y**2 + q * x, c * z**2 + r_ * y),
            ])
            div_free_list = [make_div_free(i)[0] for i in range(4)]
            cands = [f_bad] + div_free_list
            reasons = [
                ("concept", r"Its divergence is identically $0$ on $\mathbb{R}^3$, so it can be written as $\nabla\times\mathbf{G}$."),
                ("theorem", r"Although its curl is nonzero, its divergence vanishes everywhere on $\mathbb{R}^3$, so it is a curl."),
                ("calculation", r"Computing $f_x+g_y+h_z$ gives $0$ identically, so a smooth vector potential $\mathbf{G}$ exists on $\mathbb{R}^3$."),
                ("concept", r"This field is divergence-free everywhere on $\mathbb{R}^3$, which means it is the curl of a smooth field."),
            ]

        opts = [rf"${vec(fld)}$" for fld in cands]
        if len(set(opts)) == 5:
            # Verify divergence behavior on test_pts
            divs = [[abs(_num_div(fld, pt)) for pt in test_pts] for fld in cands]
            if mode == "can":
                if max(divs[0]) < 1e-7 and all(max(d) > 1e-3 for d in divs[1:]):
                    break
            else:
                if max(divs[0]) > 1e-3 and all(max(d) < 1e-7 for d in divs[1:]):
                    break

    # The fields are listed in the stem with shuffled labels, so the answer is not always the first one.
    display_order = list(range(5))
    rng.shuffle(display_order)
    labels = [None] * 5
    definitions = []
    for number, index in enumerate(display_order, 1):
        labels[index] = rf"$\mathbf{{F}}_{number}$"
        definitions.append(rf"$\mathbf{{F}}_{number}(x,y,z)={vec(cands[index])}$")

    if mode == "can":
        stem = r"Which of the following smooth vector fields on $\mathbb{R}^3$ CAN be written as $\mathbf{F}=\nabla\times\mathbf{G}$ for some smooth vector field $\mathbf{G}$ on $\mathbb{R}^3$?"
        sol = [
            r"For any $C^2$ vector field $\mathbf{G}$, the identity $\nabla\cdot(\nabla\times\mathbf{G})=0$ holds everywhere.",
            r"On all of $\mathbb{R}^3$, a smooth vector field is a curl if and only if $\nabla\cdot\mathbf{F}=0$ identically.",
            rf"Computing $f_x+g_y+h_z$ for each field, only {labels[0]} has divergence $0$ everywhere; the other four divergences are not identically $0$. In fact {labels[0]} is the curl of $\mathbf{{G}}={vec(g_pot)}$, so the answer is {labels[0]}.",
        ]
        check_fn = lambda cands=cands: [all(abs(_num_div(fld, pt)) < 1e-6 for pt in test_pts) for fld in cands]
    else:
        stem = r"Which of the following smooth vector fields on $\mathbb{R}^3$ CANNOT be written as $\mathbf{F}=\nabla\times\mathbf{G}$ for any $C^2$ vector field $\mathbf{G}$ on $\mathbb{R}^3$?"
        sol = [
            r"If $\mathbf{F}=\nabla\times\mathbf{G}$ for a $C^2$ vector field $\mathbf{G}$, then $\nabla\cdot\mathbf{F}=\nabla\cdot(\nabla\times\mathbf{G})=0$ everywhere.",
            rf"The divergence of {labels[0]} is ${tex(_sym_div(cands[0]))}$, which is not identically $0$, so {labels[0]} cannot be a curl.",
            rf"Every other choice has divergence $0$ everywhere on $\mathbb{{R}}^3$, so each of them is a curl. The answer is {labels[0]}.",
        ]
        check_fn = lambda cands=cands: [any(abs(_num_div(fld, pt)) > 1e-4 for pt in test_pts) for fld in cands]

    stem += "\n\n" + ";\n".join(definitions) + "."

    return Q(
        stem=stem,
        answer=labels[0],
        distractors=[(labels[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=r"The divergence of any curl is identically zero: $\nabla\cdot(\nabla\times\mathbf{G})=0$. On $\mathbb{R}^3$, a smooth field can be written as a curl precisely when its divergence is identically $0$.",
        hints=[
            r"Apply the divergence operator to the equation $\mathbf{F}=\nabla\times\mathbf{G}$.",
            r"Check $\nabla\cdot\mathbf{F}=f_x+g_y+h_z$ for each candidate field across all $(x,y,z)$.",
        ],
        check=check_fn,
    )


# ---------------------------------------------------------------------------
# 11. Divergence shortcut with curl identity (Level 3, theorem-choice, curl-div-identities)
# ---------------------------------------------------------------------------

@family("vec_curl_div.div_with_curl_shortcut", ["curl-div-identities", "divergence", "curl"], 3, "theorem-choice", 70, "Using div(curl G) = 0 to simplify divergence")
def div_with_curl_shortcut(rng):
    while True:
        a, b, c_h = (nz(rng, -3, 3) for _ in range(3))
        d, e, m = (nz(rng, -3, 3) for _ in range(3))
        p, q, r_ = (nz(rng, -2, 2) for _ in range(3))
        coeff = rng.choice([-3, -2, -1, 1, 2, 3])
        P = tuple(rng.choice([-2, -1, 1, 2]) for _ in range(3))

        H = (a * x**2 * y + d * z, b * y**2 + e * x * z, c_h * x * z**2 + m * y)
        G = (p * x**3 * y**2 * z, q * x**2 * y**3 * z**2, r_ * x * y**2 * z**3)

        sub = {x: P[0], y: P[1], z: P[2]}
        h1x = sp.simplify(sp.diff(H[0], x).subs(sub))
        h2y = sp.simplify(sp.diff(H[1], y).subs(sub))
        h3z = sp.simplify(sp.diff(H[2], z).subs(sub))
        ans = sp.simplify(h1x + h2y + h3z)

        divG_P = sp.simplify(_sym_div(G).subs(sub))
        w_zero = sp.Integer(0)
        w_divG = sp.simplify(ans + coeff * divG_P)
        w_sign = sp.simplify(h1x - h2y + h3z)
        w_nodiff = sp.simplify((H[0] + H[1] + H[2]).subs(sub))

        opts = [ans, w_zero, w_divG, w_sign, w_nodiff]
        if ans != 0 and divG_P != 0 and len(set(opts)) == 5:
            break

    if coeff == 1:
        comb_tex = r"\mathbf{H}+\nabla\times\mathbf{G}"
    elif coeff == -1:
        comb_tex = r"\mathbf{H}-\nabla\times\mathbf{G}"
    elif coeff > 1:
        comb_tex = rf"\mathbf{{H}}+{coeff}(\nabla\times\mathbf{{G}})"
    else:
        comb_tex = rf"\mathbf{{H}}-{abs(coeff)}(\nabla\times\mathbf{{G}})"

    def check():
        # Independently compute curl(G) explicitly and run tiny-sphere flux on H + coeff*curl(G)
        curlG = _sym_curl(G)
        W = tuple(H[i] + coeff * curlG[i] for i in range(3))
        return _num_div(W, P)

    return Q(
        stem=(
            rf"Let $\mathbf{{H}}(x,y,z)={vec(H)}$ and $\mathbf{{G}}(x,y,z)={vec(G)}$. "
            rf"Evaluate $\nabla\cdot({comb_tex})$ at the point $P{_pt_str(P)}$."
        ),
        answer=ans,
        distractors=[
            (w_zero, "misread", r"Assumed the entire expression has zero divergence because of the $\nabla\times\mathbf{G}$ term, forgetting $\nabla\cdot\mathbf{H}$."),
            (w_divG, "theorem", r"Replaced $\nabla\cdot(\nabla\times\mathbf{G})$ by $\nabla\cdot\mathbf{G}$ instead of using $\nabla\cdot(\nabla\times\mathbf{G})=0$."),
            (w_sign, "sign", r"Used the curl-divergence identity correctly, but subtracted the $y$-partial in $\nabla\cdot\mathbf{H}(P)$."),
            (w_nodiff, "formula", r"Summed the components of $\mathbf{H}$ at $P$ instead of taking partial derivatives."),
        ],
        solution=[
            rf"By linearity of divergence and the identity $\nabla\cdot(\nabla\times\mathbf{{G}})=0$ for any $C^2$ field $\mathbf{{G}}$, we have $\nabla\cdot({comb_tex})=\nabla\cdot\mathbf{{H}}$.",
            rf"Compute $\nabla\cdot\mathbf{{H}}={tex(_sym_div(H))}$ without ever differentiating $\mathbf{{G}}$.",
            rf"Evaluating at $P{_pt_str(P)}$ gives $({tex(h1x)})+({tex(h2y)})+({tex(h3z)})={tex(ans)}$.",
        ],
        idea=r"Because divergence is linear and $\nabla\cdot(\nabla\times\mathbf{G})=0$ for every $C^2$ field $\mathbf{G}$, any curl term inside a divergence drops out immediately.",
        hints=[
            r"Do not compute $\nabla\times\mathbf{G}$ directly; apply linearity of $\nabla\cdot$ first.",
            r"What is $\nabla\cdot(\nabla\times\mathbf{G})$ for any smooth vector field $\mathbf{G}$?",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. Divergence of a radial power field (Level 4, unfamiliar, divergence)
# ---------------------------------------------------------------------------

@family("vec_curl_div.radial_div", ["divergence", "chain-rule"], 4, "unfamiliar", 105, "Divergence of a radial power field")
def radial_div(rng):
    # Points with clean integer radius r = 3 or r = 5
    pts_r3 = [
        (sx * p[0], sy * p[1], sz * p[2])
        for p in ((1, 2, 2), (2, 1, 2), (2, 2, 1))
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    pts_r5 = [
        (sx * p[0], sy * p[1], sz * p[2])
        for p in ((0, 3, 4), (0, 4, 3), (3, 0, 4), (4, 0, 3), (3, 4, 0), (4, 3, 0))
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        if not (p[0] == 0 and sx == -1) and not (p[1] == 0 and sy == -1) and not (p[2] == 0 and sz == -1)
    ]

    while True:
        R = rng.choice([3, 5])
        P = rng.choice(pts_r3 if R == 3 else pts_r5)
        p = rng.choice([-2, -1, 1, 2])
        c = nz(rng, -4, 4)

        R_sp = sp.Integer(R)
        ans = sp.simplify(c * (p + 3) * R_sp**p)
        w_no3 = sp.simplify(c * p * R_sp**p)
        w_1d = sp.simplify(c * (p + 1) * R_sp**p)
        w_2d = sp.simplify(c * (p + 2) * R_sp**p)
        w_pow = sp.simplify(c * (p + 3) * R_sp**(p - 1))
        opts = [ans, w_no3, w_1d, w_2d, w_pow]
        if len(set(opts)) == 5:
            break

    if c == 1:
        c_prefix = ""
    elif c == -1:
        c_prefix = "-"
    else:
        c_prefix = f"{c}"
    if p == 1:
        field_tex = rf"{c_prefix}r\mathbf{{r}}"
    elif p == -1:
        field_tex = rf"\frac{{{c_prefix}\mathbf{{r}}}}{{r}}" if c in (-1, 1) else rf"\frac{{{c}\mathbf{{r}}}}{{r}}"
    elif p == -2:
        field_tex = rf"\frac{{{c_prefix}\mathbf{{r}}}}{{r^2}}" if c in (-1, 1) else rf"\frac{{{c}\mathbf{{r}}}}{{r^2}}"
    else:
        field_tex = rf"{c_prefix}r^{{{p}}}\mathbf{{r}}"

    def lead(n):
        return {1: "", -1: "-"}.get(n, str(n))

    rp_tex = "r" if p == 1 else rf"r^{{{p}}}"
    Rp_tex = str(R) if p == 1 else rf"{R}^{{{p}}}"

    r2 = x**2 + y**2 + z**2
    F_cart = (
        c * x * r2 ** sp.Rational(p, 2),
        c * y * r2 ** sp.Rational(p, 2),
        c * z * r2 ** sp.Rational(p, 2),
    )

    return Q(
        stem=(
            r"Let $\mathbf{r}=\langle x,y,z\rangle$ and $r=\lVert\mathbf{r}\rVert=\sqrt{x^2+y^2+z^2}$ on $\mathbb{R}^3\setminus\{\mathbf{0}\}$. "
            rf"Find $\nabla\cdot\mathbf{{F}}$ at the point $P{_pt_str(P)}$ for the radial field $\mathbf{{F}}(\mathbf{{r}})={field_tex}$."
        ),
        answer=ans,
        distractors=[
            (w_no3, "formula", r"Differentiated only the scalar factor $r^p$ and omitted the $3r^p$ term from $\nabla\cdot\mathbf{r}=3$."),
            (w_1d, "concept", r"Differentiated $c r^{p+1}$ as a single-variable function instead of taking the 3D divergence."),
            (w_2d, "coordinates", r"Used $\nabla\cdot\mathbf{r}=2$ (from $\mathbb{R}^2$) instead of $\nabla\cdot\mathbf{r}=3$ in $\mathbb{R}^3$."),
            (w_pow, "algebra", r"Lowered the exponent of $r$ by $1$ as if differentiating $r^p$ without the vector factor $\mathbf{r}$."),
        ],
        solution=[
            r"Use the product rule $\nabla\cdot(\varphi\mathbf{r})=\nabla\varphi\cdot\mathbf{r}+\varphi(\nabla\cdot\mathbf{r})$ with $\nabla\cdot\mathbf{r}=3$ and $\nabla(r^p)=p r^{p-2}\mathbf{r}$.",
            rf"Here $p={p}$. Since $\mathbf{{r}}\cdot\mathbf{{r}}=r^2$, we get $\nabla({rp_tex})\cdot\mathbf{{r}}={lead(p)}{rp_tex}$, so $\nabla\cdot({rp_tex}\mathbf{{r}})={lead(p)}{rp_tex}+3{rp_tex}={lead(p + 3)}{rp_tex}$."
            + ("" if c == 1 else rf" Multiplying by the constant ${c}$ gives $\nabla\cdot\mathbf{{F}}={lead(c * (p + 3))}{rp_tex}$."),
            rf"At $P{_pt_str(P)}$, we have $r=\sqrt{{({P[0]})^2+({P[1]})^2+({P[2]})^2}}={R}$, so $(\nabla\cdot\mathbf{{F}})(P)={c*(p+3)}\cdot {Rp_tex}={tex(ans)}$.",
        ],
        idea=r"In three dimensions, $\nabla\cdot(r^p\mathbf{r})=(p+3)r^p$ on $\mathbb{R}^3\setminus\{\mathbf{0}\}$; the $+3$ comes from $\nabla\cdot\mathbf{r}=3$ (and explains why $p=-3$, the inverse-square field, is divergence-free).",
        hints=[
            r"Apply the product rule $\nabla\cdot(\varphi\mathbf{r})=\nabla\varphi\cdot\mathbf{r}+\varphi(\nabla\cdot\mathbf{r})$, or differentiate each component $c x r^p$ using $\partial r/\partial x=x/r$.",
            r"Remember that $\nabla\cdot\mathbf{r}=1+1+1=3$ in $\mathbb{R}^3$, and $\mathbf{r}\cdot\mathbf{r}=r^2$.",
        ],
        check=lambda F_cart=F_cart, P=P: _num_div(F_cart, P),
    )


# ---------------------------------------------------------------------------
# 13. Missing information: unknown functions in curl (Level 4, missing-info, curl)
# ---------------------------------------------------------------------------

@family("vec_curl_div.curl_missing_info", ["curl", "partials"], 4, "missing-info", 85, "When unknown functions drop out of the curl")
def curl_missing_info(rng):
    u_name, v_name, w_name = rng.choice([("u", "v", "w"), ("p", "q", "r"), (r"\alpha", r"\beta", r"\gamma")])
    a, b, c = (nz(rng, -4, 4) for _ in range(3))
    tpl = rng.choice([0, 1])
    if tpl == 0:
        if a == b == c:
            c = -c
        B = (a * y * z, b * x * z, c * x * y)
    else:
        d, e, m = (nz(rng, -3, 3) for _ in range(3))
        B = (a * y + d * z, b * x + e * z, c * x + m * y)

    # Variable assignments for (u(?), v(?), w(?)) in the three components
    assigns = [
        ("x", "y", "z"),  # correct: u(x), v(y), w(z) drop out of curl
        ("y", "z", "x"),  # cyclic: drops out of div, NOT curl
        ("z", "x", "y"),  # anti-cyclic: drops out of div, NOT curl
        ("x", "z", "y"),  # y and z swapped
        ("y", "x", "z"),  # x and y swapped
    ]

    def fmt_comp(fn_name, var_name, base_expr):
        base_tex = tex(base_expr)
        if base_tex.startswith("-"):
            return rf"{fn_name}({var_name}){base_tex}"
        return rf"{fn_name}({var_name})+{base_tex}"

    opts = [
        rf"$\langle {fmt_comp(u_name, vx, B[0])},\; {fmt_comp(v_name, vy, B[1])},\; {fmt_comp(w_name, vz, B[2])}\rangle$"
        for (vx, vy, vz) in assigns
    ]
    curl_B = _sym_curl(B)

    var_map = {"x": x, "y": y, "z": z}

    def check():
        pt = (1.1, -0.7, 0.9)
        # Test invariance under two unrelated smooth choices of (u, v, w)
        f1 = (lambda t: t**2, lambda t: t**3, lambda t: sp.sin(t))
        f2 = (lambda t: sp.exp(t), lambda t: sp.cos(t), lambda t: t**4)
        out = []
        for vx, vy, vz in assigns:
            F1 = (f1[0](var_map[vx]) + B[0], f1[1](var_map[vy]) + B[1], f1[2](var_map[vz]) + B[2])
            F2 = (f2[0](var_map[vx]) + B[0], f2[1](var_map[vy]) + B[1], f2[2](var_map[vz]) + B[2])
            c1 = _num_curl(F1, pt)
            c2 = _num_curl(F2, pt)
            out.append(max(abs(c1[i] - c2[i]) for i in range(3)) < 1e-6)
        return out

    return Q(
        stem=(
            rf"Let ${u_name}, {v_name}, {w_name}$ be arbitrary unknown continuously differentiable functions on $\mathbb{{R}}$. "
            rf"Each field below is defined on $\mathbb{{R}}^3$ and adds unknown terms to the known field $\mathbf{{B}}(x,y,z)={vec(B)}$. "
            rf"For which vector field $\mathbf{{F}}(x,y,z)$ is $\nabla\times\mathbf{{F}}$ completely determined without knowing ${u_name}, {v_name}, {w_name}$?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", rf"These variable placements drop out of the divergence, not the curl; $\nabla\times\mathbf{{F}}$ still depends on ${u_name}'(y)$, ${v_name}'(z)$, and ${w_name}'(x)$."),
            (opts[2], "concept", rf"These terms vanish in divergence, while the curl retains derivatives of ${u_name}, {v_name}, {w_name}$."),
            (opts[3], "formula", rf"Although ${u_name}(x)$ drops out, the first curl component $h_y-g_z$ still contains ${w_name}'(y)-{v_name}'(z)$."),
            (opts[4], "formula", rf"Although ${w_name}(z)$ drops out, the third curl component $g_x-f_y$ still contains ${v_name}'(x)-{u_name}'(y)$."),
        ],
        solution=[
            r"In $\nabla\times\langle f,g,h\rangle=\langle h_y-g_z, f_z-h_x, g_x-f_y\rangle$, we never take $f_x$, $g_y$, or $h_z$.",
            rf"Therefore adding ${u_name}(x)$ to $f$, ${v_name}(y)$ to $g$, and ${w_name}(z)$ to $h$ contributes $0$ to every cross-partial derivative.",
            rf"For {opts[0]}, $\nabla\times\mathbf{{F}}={vec(curl_B)}$ regardless of ${u_name},{v_name},{w_name}$; every other option leaves at least one unknown derivative in the curl.",
        ],
        idea=r"Curl uses only cross-partials ($f_y, f_z, g_x, g_z, h_x, h_y$), so a term in the $x$-component depending only on $x$ (and similarly $y$ in the second, $z$ in the third) vanishes from the curl.",
        hints=[
            r"Write out the six partial derivatives that appear in $\nabla\times\mathbf{F}$.",
            r"Which variables are NEVER differentiated in each component of $\mathbf{F}=\langle f,g,h\rangle$ when computing curl?",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 14. Product rule for divergence at a point (Level 4, multi-topic, curl-div-identities)
# ---------------------------------------------------------------------------

@family("vec_curl_div.div_product_rule", ["curl-div-identities", "divergence", "gradient"], 4, "multi-topic", 85, "Divergence of a scalar multiple of a vector field")
def div_product_rule(rng):
    pt_name = rng.choice(["P", "Q", "A"])
    s_name = rng.choice([r"\varphi", r"\psi", "u"])
    while True:
        c = rng.choice([-4, -3, -2, 2, 3, 4])
        d = nz(rng, -4, 4)
        a = tuple(nz(rng, -3, 3) for _ in range(3))
        b = tuple(nz(rng, -3, 3) for _ in range(3))
        dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        ans = sp.Integer(dot + c * d)
        w_const = sp.Integer(c * d)
        w_dot = sp.Integer(dot)
        w_sign = sp.Integer(dot - c * d)
        w_noc = sp.Integer(dot + d)
        opts = [ans, w_const, w_dot, w_sign, w_noc]
        if dot != 0 and len(set(opts)) == 5:
            break

    def check():
        # Construct concrete smooth phi and F realizing the given data at (0, 0, 0)
        phi0 = c + a[0] * x + a[1] * y + a[2] * z
        F0 = (b[0] + d * x, sp.Integer(b[1]), sp.Integer(b[2]))
        W = (phi0 * F0[0], phi0 * F0[1], phi0 * F0[2])
        return _num_div(W, (0, 0, 0))

    return Q(
        stem=(
            rf"At a point ${pt_name}$, a smooth scalar function ${s_name}$ and a smooth vector field $\mathbf{{F}}$ satisfy "
            rf"${s_name}({pt_name})={c}$, $\nabla {s_name}({pt_name})={vec(a)}$, $\mathbf{{F}}({pt_name})={vec(b)}$, and $(\nabla\cdot\mathbf{{F}})({pt_name})={d}$. "
            rf"Find $\nabla\cdot({s_name}\mathbf{{F}})$ at ${pt_name}$."
        ),
        answer=ans,
        distractors=[
            (w_const, "formula", rf"Treated ${s_name}$ as a constant and dropped the $\nabla {s_name}\cdot\mathbf{{F}}$ term from the product rule."),
            (w_dot, "formula", rf"Dropped the ${s_name}(\nabla\cdot\mathbf{{F}})$ term from the product rule."),
            (w_sign, "sign", rf"Subtracted ${s_name}(\nabla\cdot\mathbf{{F}})$ instead of adding it in the product rule."),
            (w_noc, "calculation", rf"Forgot to multiply $(\nabla\cdot\mathbf{{F}})({pt_name})$ by ${s_name}({pt_name})$."),
        ],
        solution=[
            rf"Use the divergence product rule: $\nabla\cdot({s_name}\mathbf{{F}})=\nabla {s_name}\cdot\mathbf{{F}}+{s_name}(\nabla\cdot\mathbf{{F}})$.",
            rf"Compute the dot product at ${pt_name}$: $\nabla {s_name}({pt_name})\cdot\mathbf{{F}}({pt_name})=({a[0]})({b[0]})+({a[1]})({b[1]})+({a[2]})({b[2]})={dot}$.",
            rf"Therefore $\nabla\cdot({s_name}\mathbf{{F}})({pt_name})={dot}+({c})({d})={tex(ans)}$.",
        ],
        idea=r"The product rule for divergence is $\nabla\cdot(\varphi\mathbf{F})=\nabla\varphi\cdot\mathbf{F}+\varphi(\nabla\cdot\mathbf{F})$, which follows directly from applying the single-variable product rule to each component.",
        hints=[
            r"Apply the product rule to $\partial_x(\varphi f)+\partial_y(\varphi g)+\partial_z(\varphi h)$ and group the terms.",
            r"Combine the derivatives of $\varphi$ into $\nabla\varphi\cdot\mathbf{F}$ and the derivatives of $\mathbf{F}$ into $\varphi(\nabla\cdot\mathbf{F})$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. Zero curl and domain topology in 3D (Level 5, counterexample, curl-div-identities)
# ---------------------------------------------------------------------------

@family("vec_curl_div.zero_curl_domain", ["curl-div-identities", "conservative-test", "curl"], 5, "counterexample", 95, "Zero curl and simply connected domains in space")
def zero_curl_domain(rng):
    scenario = rng.choice(["vortex", "inverse_sq", "non_irrot"])
    k = nz(rng, -4, 4)
    x0, y0, z0 = (rng.randint(-2, 2) for _ in range(3))
    c0 = rng.choice([-2, -1, 0, 1, 2])
    dx, dy, dz = x - x0, y - y0, z - z0

    if scenario == "inverse_sq":
        R2 = dx**2 + dy**2 + dz**2
        R3 = R2 ** sp.Rational(3, 2)
        F = (k * dx / R3, k * dy / R3, k * dz / R3)
        dom_desc = rf"its natural domain $D=\mathbb{{R}}^3\setminus\{{{_pt_str((x0, y0, z0))}\}}$"
        ax = None
        correct_idx = 1
        phi_num = rf"\frac{{{-k}}}" if k < 0 else rf"-\frac{{{k}}}"
        sol = [
            rf"The domain $D=\mathbb{{R}}^3\setminus\{{{_pt_str((x0, y0, z0))}\}}$ removes a single point from $\mathbb{{R}}^3$, so every closed loop in $D$ can be shrunk to a point within $D$; hence $D$ is simply connected.",
            rf"Moreover, $\mathbf{{F}}=\nabla\varphi$ on all of $D$ for $\varphi(x,y,z)={phi_num}{{\sqrt{{{tex(dx**2)}+{tex(dy**2)}+{tex(dz**2)}}}}}$, so $\nabla\times\mathbf{{F}}=\mathbf{{0}}$ and $\mathbf{{F}}$ is conservative on $D$.",
        ]
    else:
        ax = rng.choice([0, 1, 2])
        sgn1 = -1 if scenario == "vortex" else 1
        if ax == 2:
            rp2 = dx**2 + dy**2
            F = (sgn1 * k * dy / rp2, k * dx / rp2, sp.Integer(c0))
            line_desc = rf"the line $x={x0},\; y={y0}$"
        elif ax == 0:
            rp2 = dy**2 + dz**2
            F = (sp.Integer(c0), sgn1 * k * dz / rp2, k * dy / rp2)
            line_desc = rf"the line $y={y0},\; z={z0}$"
        else:
            rp2 = dx**2 + dz**2
            F = (k * dz / rp2, sp.Integer(c0), sgn1 * k * dx / rp2)
            line_desc = rf"the line $x={x0},\; z={z0}$"
        dom_desc = rf"its natural domain $D$ ($\mathbb{{R}}^3$ minus {line_desc})"

        # The one pair of cross-partials that involves both rational components.
        n1, n2, i1, i2, v1, v2 = {
            2: ("g_x", "f_y", 1, 0, x, y),
            0: ("h_y", "g_z", 2, 1, y, z),
            1: ("f_z", "h_x", 0, 2, z, x),
        }[ax]
        p1, p2 = sp.factor(sp.diff(F[i1], v1)), sp.factor(sp.diff(F[i2], v2))

        if scenario == "vortex":
            correct_idx = 0
            sol = [
                rf"Direct differentiation gives ${n1}={tex(p1)}={n2}$, and all other cross-partials are $0$. Hence $\nabla\times\mathbf{{F}}=\mathbf{{0}}$ at every point of $D$.",
                rf"However, $D$ omits {line_desc}, so a circle looping around that line cannot be shrunk to a point in $D$; thus $D$ is not simply connected, and zero curl alone does not settle the question.",
                rf"The circulation of $\mathbf{{F}}$ around a unit circle centered on {line_desc}, in a plane perpendicular to it, is $\pm {2 * abs(k)}\pi$ (the sign depends on the direction). It is not $0$, so $\mathbf{{F}}$ is not conservative on $D$.",
            ]
        else:
            correct_idx = 2
            sol = [
                rf"Compute the cross-partials of the two rational components: ${n1}={tex(p1)}$ and ${n2}={tex(p2)}$. These are negatives of each other, so ${n1}-{n2}={tex(sp.factor(p1 - p2))}$.",
                r"This component of $\nabla\times\mathbf{F}$ is not identically $0$ on $D$. A $C^1$ conservative field has zero curl everywhere, so $\mathbf{F}$ is not conservative on $D$.",
            ]

    statements = [
        r"$\nabla\times\mathbf{F}=\mathbf{0}$ on $D$, yet $\mathbf{F}$ is not conservative on $D$; this is possible because $D$ is not simply connected.",
        r"$\nabla\times\mathbf{F}=\mathbf{0}$ on $D$, and $\mathbf{F}$ is conservative on $D$ because $D$ is simply connected.",
        r"$\nabla\times\mathbf{F}$ is not identically $\mathbf{0}$ on $D$, so $\mathbf{F}$ is not conservative on $D$.",
        r"$\nabla\times\mathbf{F}=\mathbf{0}$ on $D$, and $\mathbf{F}$ is not conservative on $D$ because $\nabla\cdot\mathbf{F}$ is not identically $0$ on $D$.",
        r"$\nabla\times\mathbf{F}$ is not identically $\mathbf{0}$ on $D$, yet $\mathbf{F}$ is still conservative on $D$.",
    ]

    # Distractor reasons tailored to each scenario
    reasons_map = {
        0: ("region", r"When $D$ is simply connected (or when $\nabla\times\mathbf{F}\neq\mathbf{0}$), this statement misdiagnoses the domain or the curl."),
        1: ("region", r"Zero curl guarantees a conservative field only on a simply connected domain; removing a line from $\mathbb{R}^3$ destroys simple connectedness."),
        2: ("calculation", r"A careful quotient-rule calculation shows $\nabla\times\mathbf{F}=\mathbf{0}$ everywhere on $D$."),
        3: ("concept", r"Being conservative is unrelated to $\nabla\cdot\mathbf{F}=0$, and in fact $\nabla\cdot\mathbf{F}=0$ holds here anyway."),
        4: ("theorem", r"Every $C^1$ conservative field satisfies $\nabla\times\nabla\varphi=\mathbf{0}$, so a field with nonzero curl can never be conservative."),
    }
    if scenario == "inverse_sq":
        reasons_map[0] = ("region", r"Removing a single point from $\mathbb{R}^3$ still leaves a simply connected domain (unlike removing a point from $\mathbb{R}^2$), and $\mathbf{F}$ has an explicit potential.")
    elif scenario == "non_irrot":
        reasons_map[0] = ("calculation", r"The two rational components have the same sign, so their cross-partials do not match and $\nabla\times\mathbf{F}$ is not identically $\mathbf{0}$ on $D$.")
        reasons_map[1] = ("calculation", r"Here $\nabla\times\mathbf{F}$ is not identically $\mathbf{0}$ on $D$ (and $D$ is not simply connected), so $\mathbf{F}$ is not conservative.")
        reasons_map[3] = ("concept", r"The curl is not identically $\mathbf{0}$ here, and the divergence never decides whether a field is conservative.")

    order = [correct_idx] + [i for i in range(5) if i != correct_idx]
    distractors = [(statements[i], reasons_map[i][0], reasons_map[i][1]) for i in order[1:]]
    sol.append(f"Therefore the correct statement is: {statements[correct_idx]}")

    def check():
        test_pts = [
            (x0 + 1.3, y0 + 0.5, z0 + 0.7),
            (x0 - 0.8, y0 + 1.4, z0 - 0.3),
            (x0 + 0.6, y0 - 1.1, z0 + 1.5),
        ]
        curl_zero = all(max(abs(v) for v in _num_curl(F, pt)) < 1e-6 for pt in test_pts)
        div_zero = all(abs(_num_div(F, pt)) < 1e-6 for pt in test_pts)

        # Safe closed circles strictly inside D
        if ax is None:
            circles = [
                ((x0, y0, z0), (1, 0, 0), (0, 1, 0), 1),
                ((x0, y0, z0), (0, 1, 0), (0, 0, 1), 1),
                ((x0, y0, z0), (1, 0, 0), (0, 0, 1), 1),
            ]
        elif ax == 2:
            circles = [
                ((x0, y0, z0), (1, 0, 0), (0, 1, 0), 1),
                ((x0 + 2, y0 + 2, z0 + 2), (0, 1, 0), (0, 0, 1), 0.5),
            ]
        elif ax == 0:
            circles = [
                ((x0, y0, z0), (0, 1, 0), (0, 0, 1), 1),
                ((x0 + 2, y0 + 2, z0 + 2), (1, 0, 0), (0, 1, 0), 0.5),
            ]
        else:
            circles = [
                ((x0, y0, z0), (1, 0, 0), (0, 0, 1), 1),
                ((x0 + 2, y0 + 2, z0 + 2), (1, 0, 0), (0, 1, 0), 0.5),
            ]
        circ_zero = all(abs(_num_circ_circle(F, c, u, v, rad)) < 1e-6 for c, u, v, rad in circles)
        is_cons = curl_zero and circ_zero
        truths = [
            curl_zero and (not is_cons),
            curl_zero and is_cons,
            not curl_zero,
            curl_zero and (not div_zero),
            (not curl_zero) and is_cons,
        ]
        return [truths[i] for i in order]

    return Q(
        stem=rf"Consider the vector field $\mathbf{{F}}(x,y,z)={vec(F)}$ on {dom_desc}. Which statement is true?",
        answer=statements[correct_idx],
        distractors=distractors,
        solution=sol,
        idea=r"In $\mathbb{R}^3$, $\nabla\times\mathbf{F}=\mathbf{0}$ guarantees that $\mathbf{F}$ is conservative on a simply connected domain. Removing a single point from $\mathbb{R}^3$ keeps the domain simply connected, whereas removing a line breaks simple connectedness.",
        hints=[
            r"First check whether $\nabla\times\mathbf{F}=\mathbf{0}$ on $D$.",
            r"Next check whether every closed loop in $D$ can be shrunk to a point inside $D$: a missing point in $\mathbb{R}^3$ can be slipped around, whereas a missing line cannot.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 16. General curl-divergence vector identities (Level 5, equivalent, curl-div-identities)
# ---------------------------------------------------------------------------

@family("vec_curl_div.vector_identities", ["curl-div-identities", "divergence", "curl", "gradient"], 4, "equivalent", 85, "General identities for curl and divergence")
def vector_identities(rng):
    s1, s2, f_sym, g_sym = rng.choice([
        (r"\varphi", r"\psi", r"\mathbf{F}", r"\mathbf{G}"),
        ("u", "v", r"\mathbf{F}", r"\mathbf{G}"),
        (r"\varphi", r"\psi", r"\mathbf{P}", r"\mathbf{Q}"),
    ])
    grp = rng.choice([0, 1, 2, 3, 4])
    c_val = rng.choice([2, 3, 4])

    # Concrete generic smooth test objects for independent numerical verification
    phi_t = x**2 * y + z**3 + x * z
    psi_t = x * y**2 - 2 * x * z + y**3
    F_t = (x**2 * z + y, y**3 * x - z, z**2 * y + x)
    G_t = (y * z**2 - x, x**2 * z + y, x * y**2 + z**2)
    g_phi = _sym_grad(phi_t)
    g_psi = _sym_grad(psi_t)
    test_pts = [(1.1, -0.7, 0.9), (-0.5, 1.3, 0.6)]

    def dot3(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def cross3(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])

    if grp == 0:
        lhs_tex = rf"\nabla\cdot({s1}{f_sym})"
        opts = [
            rf"$\nabla\cdot({s1}{f_sym})=\nabla {s1}\cdot {f_sym}+{s1}(\nabla\cdot {f_sym})$",
            rf"$\nabla\cdot({s1}{f_sym})={s1}(\nabla\cdot {f_sym})$",
            rf"$\nabla\cdot({s1}{f_sym})=\nabla {s1}\cdot {f_sym}-{s1}(\nabla\cdot {f_sym})$",
            rf"$\nabla\cdot({s1}{f_sym})=\nabla {s1}\cdot {f_sym}$",
            rf"$\nabla\cdot({s1}{f_sym})=(\nabla {s1}\cdot {f_sym})(\nabla\cdot {f_sym})$",
        ]
        distractors = [
            (opts[1], "formula", rf"Treats ${s1}$ as a constant and drops the $\nabla {s1}\cdot {f_sym}$ product-rule term."),
            (opts[2], "sign", r"Uses a minus sign instead of a plus sign in the product rule."),
            (opts[3], "formula", rf"Drops the ${s1}(\nabla\cdot {f_sym})$ product-rule term."),
            (opts[4], "algebra", r"Multiplies the two terms instead of adding them as required by the product rule."),
        ]
        sol = [
            rf"Write ${f_sym}=\langle f,g,h\rangle$ and expand: $\partial_x({s1} f)+\partial_y({s1} g)+\partial_z({s1} h)=({s1}_x f+{s1}_y g+{s1}_z h)+{s1}(f_x+g_y+h_z)$.",
            rf"Rewrite in vector notation to obtain {opts[0]}.",
        ]

        def check():
            pF = tuple(phi_t * comp for comp in F_t)
            out = [True] * 5
            for pt in test_pts:
                lhs = _num_div(pF, pt)
                gp = _eval_field_float(g_phi, pt)
                fv = _eval_field_float(F_t, pt)
                pv = _eval_scalar_float(phi_t, pt)
                df = _num_div(F_t, pt)
                dp = dot3(gp, fv)
                rhs_list = [dp + pv * df, pv * df, dp - pv * df, dp, dp * df]
                for i in range(5):
                    if abs(lhs - rhs_list[i]) > 1e-5:
                        out[i] = False
            return out

    elif grp == 1:
        lhs_tex = rf"\nabla\times({s1}{f_sym})"
        opts = [
            rf"$\nabla\times({s1}{f_sym})=\nabla {s1}\times {f_sym}+{s1}(\nabla\times {f_sym})$",
            rf"$\nabla\times({s1}{f_sym})={f_sym}\times\nabla {s1}+{s1}(\nabla\times {f_sym})$",
            rf"$\nabla\times({s1}{f_sym})={s1}(\nabla\times {f_sym})$",
            rf"$\nabla\times({s1}{f_sym})=\nabla {s1}\times {f_sym}-{s1}(\nabla\times {f_sym})$",
            rf"$\nabla\times({s1}{f_sym})=\nabla {s1}\times(\nabla\times {f_sym})$",
        ]
        distractors = [
            (opts[1], "orientation", rf"Reverses the cross product order to ${f_sym}\times\nabla {s1}=-\nabla {s1}\times {f_sym}$."),
            (opts[2], "formula", rf"Treats ${s1}$ as a constant and drops the $\nabla {s1}\times {f_sym}$ term."),
            (opts[3], "sign", r"Subtracts the second product-rule term instead of adding it."),
            (opts[4], "concept", r"Takes the cross product of derivatives instead of applying the sum form of the product rule."),
        ]
        sol = [
            rf"Write ${f_sym}=\langle f,g,h\rangle$. In the first component, $\partial_y({s1} h)-\partial_z({s1} g)=({s1}_y h-{s1}_z g)+{s1}(h_y-g_z)$, which is the first component of $\nabla {s1}\times {f_sym}+{s1}(\nabla\times {f_sym})$.",
            rf"The other two components match cyclically, giving {opts[0]}.",
        ]

        def check():
            pF = tuple(phi_t * comp for comp in F_t)
            out = [True] * 5
            for pt in test_pts:
                lhs = _num_curl(pF, pt)
                gp = _eval_field_float(g_phi, pt)
                fv = _eval_field_float(F_t, pt)
                pv = _eval_scalar_float(phi_t, pt)
                cf = _num_curl(F_t, pt)
                cr = cross3(gp, fv)
                cr_rev = cross3(fv, gp)
                cr_c = cross3(gp, cf)
                rhs_list = [
                    tuple(cr[m] + pv * cf[m] for m in range(3)),
                    tuple(cr_rev[m] + pv * cf[m] for m in range(3)),
                    tuple(pv * cf[m] for m in range(3)),
                    tuple(cr[m] - pv * cf[m] for m in range(3)),
                    cr_c,
                ]
                for i in range(5):
                    if max(abs(lhs[m] - rhs_list[i][m]) for m in range(3)) > 1e-5:
                        out[i] = False
            return out

    elif grp == 2:
        lhs_tex = rf"\nabla\cdot({f_sym}\times {g_sym})"
        opts = [
            rf"$\nabla\cdot({f_sym}\times {g_sym})={g_sym}\cdot(\nabla\times {f_sym})-{f_sym}\cdot(\nabla\times {g_sym})$",
            rf"$\nabla\cdot({f_sym}\times {g_sym})={g_sym}\cdot(\nabla\times {f_sym})+{f_sym}\cdot(\nabla\times {g_sym})$",
            rf"$\nabla\cdot({f_sym}\times {g_sym})={f_sym}\cdot(\nabla\times {g_sym})-{g_sym}\cdot(\nabla\times {f_sym})$",
            rf"$\nabla\cdot({f_sym}\times {g_sym})=(\nabla\cdot {f_sym})(\nabla\cdot {g_sym})$",
            rf"$\nabla\cdot({f_sym}\times {g_sym})=(\nabla\times {f_sym})\cdot(\nabla\times {g_sym})$",
        ]
        distractors = [
            (opts[1], "sign", r"Uses a plus sign instead of the minus sign caused by swapping the cross-product order."),
            (opts[2], "orientation", r"Negates the right-hand side by reversing the order of the two terms."),
            (opts[3], "concept", r"Incorrectly assumes divergence distributes as a product over a cross product."),
            (opts[4], "formula", r"Differentiates both factors at once instead of following the product rule."),
        ]
        sol = [
            rf"Write ${f_sym}=\langle a_1,a_2,a_3\rangle$ and ${g_sym}=\langle b_1,b_2,b_3\rangle$, so $\nabla\cdot({f_sym}\times {g_sym})=\partial_x(a_2b_3-a_3b_2)+\partial_y(a_3b_1-a_1b_3)+\partial_z(a_1b_2-a_2b_1)$.",
            rf"The terms that differentiate ${f_sym}$ are $b_1(\partial_y a_3-\partial_z a_2)+b_2(\partial_z a_1-\partial_x a_3)+b_3(\partial_x a_2-\partial_y a_1)={g_sym}\cdot(\nabla\times {f_sym})$.",
            rf"The terms that differentiate ${g_sym}$ are $-a_1(\partial_y b_3-\partial_z b_2)-a_2(\partial_z b_1-\partial_x b_3)-a_3(\partial_x b_2-\partial_y b_1)=-{f_sym}\cdot(\nabla\times {g_sym})$. Adding both groups gives {opts[0]}.",
        ]

        def check():
            FxG = cross3(F_t, G_t)
            out = [True] * 5
            for pt in test_pts:
                lhs = _num_div(FxG, pt)
                fv = _eval_field_float(F_t, pt)
                gv = _eval_field_float(G_t, pt)
                cf = _num_curl(F_t, pt)
                cg = _num_curl(G_t, pt)
                df = _num_div(F_t, pt)
                dg = _num_div(G_t, pt)
                t1 = dot3(gv, cf)
                t2 = dot3(fv, cg)
                rhs_list = [t1 - t2, t1 + t2, t2 - t1, df * dg, dot3(cf, cg)]
                for i in range(5):
                    if abs(lhs - rhs_list[i]) > 1e-5:
                        out[i] = False
            return out

    elif grp == 3:
        lhs_tex = rf"\nabla\cdot(\nabla {s1}\times\nabla {s2})"
        opts = [
            rf"$\nabla\cdot(\nabla {s1}\times\nabla {s2})=0$",
            rf"$\nabla\cdot(\nabla {s1}\times\nabla {s2})=\nabla {s1}\cdot\nabla {s2}$",
            rf"$\nabla\cdot(\nabla {s1}\times\nabla {s2})=(\nabla\cdot\nabla {s1})(\nabla\cdot\nabla {s2})$",
            rf"$\nabla\cdot(\nabla {s1}\times\nabla {s2})=\nabla\cdot(\nabla {s1})+\nabla\cdot(\nabla {s2})$",
            rf"$\nabla\cdot(\nabla {s1}\times\nabla {s2})=\nabla\cdot(\nabla {s1})-\nabla\cdot(\nabla {s2})$",
        ]
        distractors = [
            (opts[1], "formula", r"Confuses the divergence of a cross product with a dot product of gradients."),
            (opts[2], "concept", r"Assumes divergence distributes as a product of Laplacians."),
            (opts[3], "formula", r"Assumes divergence turns a cross product into a sum of divergences."),
            (opts[4], "sign", r"Keeps the minus sign of the cross-product rule but replaces the two curl terms, which are zero, by Laplacians."),
        ]
        sol = [
            rf"Apply $\nabla\cdot(\mathbf{{A}}\times\mathbf{{B}})=\mathbf{{B}}\cdot(\nabla\times\mathbf{{A}})-\mathbf{{A}}\cdot(\nabla\times\mathbf{{B}})$ with $\mathbf{{A}}=\nabla {s1}$ and $\mathbf{{B}}=\nabla {s2}$.",
            rf"Since $\nabla\times(\nabla {s1})=\mathbf{{0}}$ and $\nabla\times(\nabla {s2})=\mathbf{{0}}$, both terms vanish, giving {opts[0]}.",
        ]

        def check():
            W = cross3(g_phi, g_psi)
            out = [True] * 5
            for pt in test_pts:
                lhs = _num_div(W, pt)
                gp1 = _eval_field_float(g_phi, pt)
                gp2 = _eval_field_float(g_psi, pt)
                lap1 = _num_div(g_phi, pt)
                lap2 = _num_div(g_psi, pt)
                rhs_list = [0.0, dot3(gp1, gp2), lap1 * lap2, lap1 + lap2, lap1 - lap2]
                for i in range(5):
                    if abs(lhs - rhs_list[i]) > 1e-5:
                        out[i] = False
            return out

    else:
        lhs_tex = rf"\nabla\times({c_val}{f_sym}+\nabla {s1})"
        opts = [
            rf"$\nabla\times({c_val}{f_sym}+\nabla {s1})={c_val}(\nabla\times {f_sym})$",
            rf"$\nabla\times({c_val}{f_sym}+\nabla {s1})={c_val}(\nabla\times {f_sym})+\nabla {s1}$",
            rf"$\nabla\times({c_val}{f_sym}+\nabla {s1})=\mathbf{{0}}$",
            rf"$\nabla\times({c_val}{f_sym}+\nabla {s1})=\nabla\times {f_sym}$",
            rf"$\nabla\times({c_val}{f_sym}+\nabla {s1})={c_val}(\nabla\times {f_sym})-\nabla {s1}$",
        ]
        distractors = [
            (opts[1], "theorem", rf"Forgot to apply curl to $\nabla {s1}$; in fact $\nabla\times(\nabla {s1})=\mathbf{{0}}$."),
            (opts[2], "misread", rf"Assumed the entire curl vanishes because of the $\nabla {s1}$ term, ignoring ${c_val}(\nabla\times {f_sym})$."),
            (opts[3], "algebra", rf"Dropped the constant multiple ${c_val}$ when pulling it outside the curl."),
            (opts[4], "sign", rf"Kept $-\nabla {s1}$ instead of using $\nabla\times(\nabla {s1})=\mathbf{{0}}$."),
        ]
        sol = [
            rf"By linearity of curl, $\nabla\times({c_val}{f_sym}+\nabla {s1})={c_val}(\nabla\times {f_sym})+\nabla\times(\nabla {s1})$.",
            rf"Because ${s1}$ is smooth, $\nabla\times(\nabla {s1})=\mathbf{{0}}$, leaving {opts[0]}.",
        ]

        def check():
            W = tuple(c_val * F_t[m] + g_phi[m] for m in range(3))
            out = [True] * 5
            for pt in test_pts:
                lhs = _num_curl(W, pt)
                cf = _num_curl(F_t, pt)
                gp = _eval_field_float(g_phi, pt)
                rhs_list = [
                    tuple(c_val * cf[m] for m in range(3)),
                    tuple(c_val * cf[m] + gp[m] for m in range(3)),
                    (0.0, 0.0, 0.0),
                    cf,
                    tuple(c_val * cf[m] - gp[m] for m in range(3)),
                ]
                for i in range(5):
                    if max(abs(lhs[m] - rhs_list[i][m]) for m in range(3)) > 1e-5:
                        out[i] = False
            return out

    return Q(
        stem=rf"Let ${s1}, {s2}$ be smooth scalar functions and ${f_sym}, {g_sym}$ be smooth vector fields on $\mathbb{{R}}^3$. Which identity holds for ${lhs_tex}$ for all such functions and fields?",
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=r"Vector calculus identities mirror single-variable product rules while respecting dot/cross order and the two fundamental vanishing identities $\nabla\times\nabla\varphi=\mathbf{0}$ and $\nabla\cdot(\nabla\times\mathbf{F})=0$.",
        hints=[
            r"Test any candidate identity on a simple concrete choice (such as a constant field or linear function) to rule out wrong signs or missing terms.",
            r"Recall the two core identities: $\nabla\times(\nabla\varphi)=\mathbf{0}$ and $\nabla\cdot(\nabla\times\mathbf{F})=0$.",
        ],
        check=check,
    )
