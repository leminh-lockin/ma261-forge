"""Question families for lines and planes in space (Purdue MA 26100, Briggs 3rd ed., Section 13.5)."""
import math
import re
import sympy as sp
from gen.core import Q, family, nz, tex, vec


# ---------------------------------------------------------------------------
# Formatting and vector helpers
# ---------------------------------------------------------------------------

def _fmt_pt(P, name=""):
    coords = ", ".join(tex(c) for c in P)
    return rf"{name}({coords})" if name else rf"({coords})"


def _fmt_linear(coeffs, names=("x", "y", "z")):
    parts = []
    for c, v in zip(coeffs, names):
        c = sp.sympify(c)
        if c == 0:
            continue
        if not parts:
            if c == 1:
                parts.append(v)
            elif c == -1:
                parts.append(f"-{v}")
            else:
                parts.append(f"{tex(c)}{v}")
        else:
            if c == 1:
                parts.append(f" + {v}")
            elif c == -1:
                parts.append(f" - {v}")
            elif c > 0:
                parts.append(f" + {tex(c)}{v}")
            else:
                parts.append(f" - {tex(-c)}{v}")
    return "".join(parts) if parts else "0"


def _fmt_plane(n, d):
    return f"{_fmt_linear(n)} = {tex(d)}"


def _norm_plane(n, d):
    """Canonical primitive integer form (n, d) with first nonzero component of n positive."""
    vals = [int(n[0]), int(n[1]), int(n[2]), int(d)]
    g = 0
    for v in vals:
        g = math.gcd(g, abs(v))
    if g > 1:
        vals = [v // g for v in vals]
    for c in vals[:3]:
        if c != 0:
            if c < 0:
                vals = [-v for v in vals]
            break
    return sp.Matrix(vals[:3]), sp.Integer(vals[3])


def _prim_vec(v, pos_lead=False):
    vals = [int(v[0]), int(v[1]), int(v[2])]
    g = 0
    for c in vals:
        g = math.gcd(g, abs(c))
    if g > 1:
        vals = [c // g for c in vals]
    if pos_lead:
        for c in vals:
            if c != 0:
                if c < 0:
                    vals = [-x for x in vals]
                break
    return sp.Matrix(vals)


def _fmt_lin_param(p0, v, var="t"):
    if isinstance(v, sp.Symbol):
        if p0 == 0:
            return f"{tex(v)}{var}"
        return f"{tex(p0)} + {tex(v)}{var}"
    p0 = sp.sympify(p0)
    v = sp.sympify(v)
    if v == 0:
        return tex(p0)
    if p0 == 0:
        if v == 1:
            return var
        if v == -1:
            return f"-{var}"
        return f"{tex(v)}{var}"
    if v == 1:
        return f"{tex(p0)} + {var}"
    if v == -1:
        return f"{tex(p0)} - {var}"
    if v > 0:
        return f"{tex(p0)} + {tex(v)}{var}"
    return f"{tex(p0)} - {tex(-v)}{var}"


def _fmt_line_vec(P, v, var="t", name=r"\mathbf{r}"):
    comps = ", ".join(_fmt_lin_param(P[i], v[i], var) for i in range(3))
    return rf"{name}({var}) = \langle {comps} \rangle"


def _fmt_sym_term(var, p0, denom, rev=False):
    p0 = sp.sympify(p0)
    denom = sp.sympify(denom)
    if rev:
        num = f"-{var}" if p0 == 0 else f"{tex(p0)} - {var}"
    else:
        if p0 == 0:
            num = var
        elif p0 > 0:
            num = f"{var} - {tex(p0)}"
        else:
            num = f"{var} + {tex(-p0)}"
    return rf"\frac{{{num}}}{{{tex(denom)}}}"


def _signed_perm(rng, vecs):
    perm = [0, 1, 2]
    rng.shuffle(perm)
    signs = [rng.choice([-1, 1]) for _ in range(3)]
    return [sp.Matrix([signs[i] * v[perm[i]] for i in range(3)]) for v in vecs]


def _distinct_nums(vals, tol=1e-5):
    floats = [float(sp.N(x, 15)) for x in vals]
    for i in range(len(floats)):
        for j in range(i):
            if abs(floats[i] - floats[j]) <= tol:
                return False
    return True


def _distinct_strs(opts):
    return len({re.sub(r"\s+", "", o) for o in opts}) == len(opts)


def _frac_steps(num, den, value):
    """'num/den = value', without repeating the value when the fraction is already reduced."""
    raw = rf"\frac{{{num}}}{{{tex(den)}}}"
    return raw if raw == tex(value) else f"{raw} = {tex(value)}"


# ---------------------------------------------------------------------------
# 1. Level 1 | lines-space | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.line_coord_plane_pierce", ["lines-space", "vector-ops"], 1, "compute", 75,
        "Where a line through two points meets a coordinate plane")
def line_coord_plane_pierce(rng):
    plane_names = [("yz", "x"), ("xz", "y"), ("xy", "z")]
    idx = rng.choice([0, 1, 2])
    pname, cname = plane_names[idx]

    while True:
        P0 = sp.Matrix([0 if i == idx else nz(rng, -4, 4) for i in range(3)])
        v = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        t1 = nz(rng, -2, 2)
        t2 = nz(rng, -2, 3)
        if t1 == t2:
            continue
        P = P0 + t1 * v
        Qpt = P0 + t2 * v
        d = Qpt - P
        w = P + Qpt
        if P[idx] == 0 or Qpt[idx] == 0 or d[idx] == 0 or w[idx] == 0:
            continue

        ans = sp.Tuple(P0[0], P0[1], P0[2])

        # D1: uses P + Q as direction vector from P
        t_d1 = sp.Rational(-P[idx], w[idx])
        p_d1 = P + t_d1 * w
        d1 = sp.Tuple(*p_d1)

        # D2: swaps base point and direction: r(t) = d + t*P
        t_d2 = sp.Rational(-d[idx], P[idx])
        p_d2 = d + t_d2 * P
        d2 = sp.Tuple(*p_d2)

        # D3: wrong sign t = +P[idx]/d[idx] in the other coordinates, target coord 0
        t_d3 = sp.Rational(P[idx], d[idx])
        p_d3 = [sp.Integer(0) if i == idx else P[i] + t_d3 * d[i] for i in range(3)]
        d3 = sp.Tuple(*p_d3)

        # D4: midpoint projected onto the coordinate plane
        p_d4 = [sp.Integer(0) if i == idx else sp.Rational(P[i] + Qpt[i], 2) for i in range(3)]
        d4 = sp.Tuple(*p_d4)

        opts = [ans, d1, d2, d3, d4]
        if len(set(opts)) == 5:
            break

    # Independent check: intersect two planes containing PQ with the coordinate plane
    ns = d.T.nullspace()
    e_idx = sp.Matrix([1 if i == idx else 0 for i in range(3)])
    M = sp.Matrix.vstack(ns[0].T, ns[1].T, e_idx.T)
    rhs = sp.Matrix([ns[0].dot(Qpt), ns[1].dot(Qpt), sp.Integer(0)])
    sol = M.LUsolve(rhs)
    check_val = sp.Tuple(sol[0], sol[1], sol[2])

    t_star = sp.Rational(-P[idx], d[idx])
    return Q(
        stem=rf"Find the point where the line through ${_fmt_pt(P, 'P')}$ and ${_fmt_pt(Qpt, 'Q')}$ intersects the ${pname}$-plane (${cname}=0$).",
        answer=ans,
        distractors=[
            (d1, "concept", "This used $P + Q$ as the direction vector instead of $\\overrightarrow{PQ} = Q - P$."),
            (d2, "algebra", "This swapped the base point and the direction vector in the line equation."),
            (d3, "sign", rf"This dropped the minus sign when solving ${cname}(t)=0$ for $t$, then used that $t$ in the other two coordinates."),
            (d4, "formula", rf"This took the midpoint of $P$ and $Q$ and set ${cname}=0$, which does not lie on the line."),
        ],
        solution=[
            rf"Direction vector: $\mathbf{{v}} = \overrightarrow{{PQ}} = Q - P = {vec(d)}$.",
            rf"Line equation: ${_fmt_line_vec(P, d)}$.",
            rf"Setting ${cname}(t) = 0$ gives ${_fmt_lin_param(P[idx], d[idx])} = 0$, so $t = {tex(t_star)}$.",
            rf"Substituting $t = {tex(t_star)}$ gives the intersection point ${_fmt_pt(P0)}$.",
        ],
        idea="Write the line parametrically from one point and the difference vector, then set the missing coordinate equal to zero.",
        hints=[
            r"Start by forming the direction vector $\overrightarrow{PQ} = Q - P$.",
            rf"Write $\mathbf{{r}}(t) = P + t\overrightarrow{{PQ}}$ and solve ${cname}(t) = 0$ for $t$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 2. Level 1 | planes | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.plane_missing_coord", ["planes", "dot-product"], 1, "compute", 75,
        "Missing coordinate of a point on a plane")
def plane_missing_coord(rng):
    idx = rng.choice([0, 1, 2])
    others = [i for i in range(3) if i != idx]

    while True:
        n = _prim_vec([nz(rng, -4, 4) for _ in range(3)], pos_lead=True)
        P = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        if n.dot(P) == 0:
            continue
        diffs = {others[0]: nz(rng, -4, 4), others[1]: nz(rng, -4, 4)}
        S = n[others[0]] * diffs[others[0]] + n[others[1]] * diffs[others[1]]
        if S == 0 or S % n[idx] != 0:
            continue
        k_val = sp.Integer(P[idx] - S // n[idx])
        if k_val == 0 or k_val == P[idx] or abs(k_val) > 9:
            continue
        Qpt = sp.Matrix([k_val if i == idx else P[i] + diffs[i] for i in range(3)])

        # D1: wrong sign when moving S to the other side
        d1 = sp.Integer(P[idx] + S // n[idx])
        # D2: assumes plane passes through origin (n . Q = 0)
        d2 = sp.Rational(-(n[others[0]] * Qpt[others[0]] + n[others[1]] * Qpt[others[1]]), n[idx])
        # D3: uses n . (Q + P) = 0 instead of n . (Q - P) = 0
        s_plus = n[others[0]] * (Qpt[others[0]] + P[others[0]]) + n[others[1]] * (Qpt[others[1]] + P[others[1]])
        d3 = sp.Rational(-s_plus, n[idx]) - P[idx]
        # D4: makes PQ parallel to n using the first known coordinate
        d4 = P[idx] + sp.Rational(diffs[others[0]] * n[idx], n[others[0]])

        opts = [k_val, d1, d2, d3, d4]
        if len(set(opts)) == 5:
            break

    # Independent check: span plane with two basis vectors of n^perp and solve P + s*u + t*w = Q(k)
    u, w = n.T.nullspace()
    e_idx = sp.Matrix([1 if i == idx else 0 for i in range(3)])
    Q_zero = sp.Matrix([0 if i == idx else Qpt[i] for i in range(3)])
    M = sp.Matrix.hstack(u, w, -e_idx)
    check_val = M.LUsolve(Q_zero - P)[2]

    lhs = " + ".join(f"({tex(n[i])})({'k' if i == idx else tex(Qpt[i])})" for i in range(3))
    q_disp = ", ".join("k" if i == idx else tex(Qpt[i]) for i in range(3))
    d_rhs = n.dot(P)
    return Q(
        stem=rf"A plane passes through ${_fmt_pt(P, 'P')}$ and has normal vector $\mathbf{{n}} = {vec(n)}$. Find the value of $k$ so that the point $Q({q_disp})$ lies on the plane.",
        answer=k_val,
        distractors=[
            (d1, "sign", "This dropped a minus sign when isolating $k$ in $\\mathbf{n}\\cdot(Q - P) = 0$."),
            (d2, "formula", "This set $\\mathbf{n}\\cdot Q = 0$, treating the plane as if it passed through the origin."),
            (d3, "sign", "This added the coordinates of $P$ instead of subtracting them in $\\mathbf{n}\\cdot(Q - P) = 0$."),
            (d4, "concept", rf"This made $\overrightarrow{{PQ}}$ proportional to $\mathbf{{n}}$ (using the ${'xyz'[others[0]]}$-components to find the ratio) instead of perpendicular to $\mathbf{{n}}$."),
        ],
        solution=[
            rf"The plane equation is $\mathbf{{n}}\cdot(\mathbf{{r}} - P) = 0$, which simplifies to ${_fmt_plane(n, d_rhs)}$.",
            rf"Substituting $Q({q_disp})$ gives ${lhs} = {tex(d_rhs)}$.",
            rf"Solving for $k$ yields $k = {tex(k_val)}$.",
        ],
        idea="Every vector from one point in a plane to another point in the plane is perpendicular to the normal vector.",
        hints=[
            r"Use $\mathbf{n}\cdot(Q - P) = 0$ (or first find $d = \mathbf{n}\cdot P$ in $ax + by + cz = d$).",
            rf"Substitute the coordinates of $Q({q_disp})$ into the plane equation and solve for $k$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 3. Level 2 | lines-space | equivalent
# ---------------------------------------------------------------------------

@family("geom_lines_planes.equivalent_line_forms", ["lines-space"], 2, "equivalent", 90,
        "Equivalent vector equation from symmetric form")
def equivalent_line_forms(rng):
    vnames = ["x", "y", "z"]
    rev = rng.choice([0, 1, 2])
    other = (rev + 1) % 3

    while True:
        P0 = sp.Matrix([rng.randint(1, 5) if i == rev else nz(rng, -4, 4) for i in range(3)])
        v = _prim_vec([
            -rng.randint(1, 4) if i == rev else nz(rng, -4, 4)
            for i in range(3)
        ])
        if v[rev] >= 0 or any(c == 0 for c in v):
            continue
        if (-P0).cross(v).is_zero_matrix or v.cross(P0).is_zero_matrix:
            continue

        s_shift = rng.choice([-1, 1])
        m_scale = rng.choice([-2, -1, 2])
        P_ans = P0 + s_shift * v
        v_ans = m_scale * v

        # D1: forgets sign flip from reversed numerator
        v_d1 = sp.Matrix([-v[i] if i == rev else v[i] for i in range(3)])
        P_d1 = P0

        # D2: wrong signs on base point
        P_d2, v_d2 = -P0, v

        # D3: right direction, point shifted off the line
        e_off = sp.Matrix([1 if i == other else 0 for i in range(3)])
        P_d3, v_d3 = P0 + e_off, v

        # D4: swaps point and direction vector
        P_d4, v_d4 = v, P0

        cands = [(P_ans, v_ans), (P_d1, v_d1), (P_d2, v_d2), (P_d3, v_d3), (P_d4, v_d4)]
        opts = [rf"${_fmt_line_vec(P_c, v_c)}$" for P_c, v_c in cands]
        if _distinct_strs(opts):
            break

    b_pos = -v[rev]
    sym_eq = " = ".join(
        _fmt_sym_term(vnames[i], P0[i], b_pos if i == rev else v[i], rev=(i == rev))
        for i in range(3)
    )

    def check():
        # Independently test each parametric line directly against the symmetric equations at 4 values of t
        def eval_sym(pt):
            vals = []
            for i in range(3):
                if i == rev:
                    vals.append(sp.Rational(P0[i] - pt[i], b_pos))
                else:
                    vals.append(sp.Rational(pt[i] - P0[i], v[i]))
            return vals[0] == vals[1] == vals[2]

        out = []
        for P_c, v_c in cands:
            if v_c.is_zero_matrix:
                out.append(False)
                continue
            ok = all(eval_sym(P_c + tv * v_c) for tv in (sp.Integer(0), sp.Integer(1), sp.Integer(-2), sp.Rational(1, 3)))
            out.append(ok)
        return out

    return Q(
        stem=rf"Which vector equation represents the exact same line as the symmetric equations ${sym_eq}$?",
        answer=opts[0],
        distractors=[
            (opts[1], "sign", rf"This ignored the reversed numerator in ${_fmt_sym_term(vnames[rev], P0[rev], b_pos, rev=True)}$, flipping the sign of that direction component."),
            (opts[2], "sign", "This read the base point with the opposite signs from the numerators."),
            (opts[3], "concept", "This has a parallel direction vector, but its base point does not satisfy the symmetric equations."),
            (opts[4], "concept", "This swapped the roles of the base point and the direction vector."),
        ],
        solution=[
            rf"Rewrite the reversed fraction as ${_fmt_sym_term(vnames[rev], P0[rev], b_pos, rev=True)} = \frac{{{vnames[rev]} - {tex(P0[rev])}}}{{{tex(v[rev])}}}$.",
            rf"The line passes through ${_fmt_pt(P0)}$ with direction $\mathbf{{v}} = {vec(v)}$.",
            rf"Any point $P_0 + s\mathbf{{v}}$ on the line and any nonzero multiple $m\mathbf{{v}}$ of the direction give the same line; taking $s = {s_shift}$ and $m = {m_scale}$ gives {opts[0]}.",
        ],
        idea="Two vector equations describe the same line if and only if their direction vectors are nonzero scalar multiples and one line's base point lies on the other.",
        hints=[
            rf"Rewrite ${_fmt_sym_term(vnames[rev], P0[rev], b_pos, rev=True)}$ with $+{vnames[rev]}$ in the numerator before reading the direction vector.",
            "Remember that a line has many valid base points and any nonzero multiple of its direction vector works.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. Level 2 | lines-space | concept
# ---------------------------------------------------------------------------

@family("geom_lines_planes.skew_intersect_parallel", ["lines-space", "line-plane-relations"], 2, "concept", 95,
        "Classifying two lines in space")
def skew_intersect_parallel(rng):
    labels = {
        "skew": "The lines are skew (neither parallel nor intersecting).",
        "inter_perp": "The lines intersect at a single point and are perpendicular.",
        "inter_nonperp": "The lines intersect at a single point and are not perpendicular.",
        "parallel": "The lines are parallel and distinct.",
        "coincident": "The lines are identical (coincident).",
    }
    case = rng.choice(["skew", "inter_nonperp", "inter_perp", "parallel", "coincident"])

    while True:
        if case == "skew":
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            v2 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            if v1.cross(v2).is_zero_matrix or v1[0] * v2[1] - v1[1] * v2[0] == 0:
                continue
            P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            t0, s0 = nz(rng, -2, 2), nz(rng, -2, 2)
            M = P1 + t0 * v1
            dz = nz(rng, -2, 2)
            P2 = M - s0 * v2 + sp.Matrix([0, 0, dz])
            if sp.Matrix.hstack(v1, v2, P2 - P1).rank() != 3:
                continue
        elif case == "inter_nonperp":
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            v2 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            if v1.cross(v2).is_zero_matrix or v1.dot(v2) == 0:
                continue
            M = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            t0 = nz(rng, -2, 2)
            s0 = nz(rng, -2, 3)
            if t0 == s0:
                continue
            P1, P2 = M - t0 * v1, M - s0 * v2
            # Ensure setting t = s gives no solution
            t_sym = sp.Symbol("t")
            if sp.linsolve([P1[i] + t_sym * v1[i] - (P2[i] + t_sym * v2[i]) for i in range(3)], (t_sym,)):
                continue
        elif case == "inter_perp":
            v1 = _prim_vec([nz(rng, -2, 2), nz(rng, -2, 2), rng.randint(-2, 2)])
            # Build an integer vector orthogonal to v1
            cand_orth = [
                sp.Matrix([-v1[1], v1[0], 0]),
                sp.Matrix([0, -v1[2], v1[1]]),
                sp.Matrix([-v1[2], 0, v1[0]]),
                sp.Matrix([v1[1] - v1[2], -v1[0], v1[0]]),
            ]
            v2 = _prim_vec(rng.choice(cand_orth))
            if v2.is_zero_matrix or v1.dot(v2) != 0 or v1.cross(v2).is_zero_matrix:
                continue
            M = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            t0 = nz(rng, -2, 2)
            s0 = nz(rng, -2, 3)
            if t0 == s0:
                continue
            P1, P2 = M - t0 * v1, M - s0 * v2
            t_sym = sp.Symbol("t")
            if sp.linsolve([P1[i] + t_sym * v1[i] - (P2[i] + t_sym * v2[i]) for i in range(3)], (t_sym,)):
                continue
        elif case == "parallel":
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            k = rng.choice([-2, -1, 2])
            v2 = k * v1
            P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            P2 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            if (P2 - P1).cross(v1).is_zero_matrix:
                continue
        else:  # coincident
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            k = rng.choice([-2, 1, 2])
            v2 = k * v1
            P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            m = nz(rng, -2, 2)
            P2 = P1 + m * v1
        break

    reasons = {
        "skew": {
            "inter_nonperp": ("calculation", "This solved only two coordinate equations and did not check that the third equation fails."),
            "inter_perp": ("concept", "This assumed the lines intersect without verifying that all three coordinates match."),
            "parallel": ("concept", "Two lines that do not intersect in space can be skew rather than parallel."),
            "coincident": ("misread", "The direction vectors are not scalar multiples, so the lines cannot coincide."),
        },
        "inter_nonperp": {
            "skew": ("concept", "This used the same parameter $t$ for both lines instead of independent parameters $t$ and $s$."),
            "inter_perp": ("calculation", "The lines intersect, but $\\mathbf{v}_1\\cdot\\mathbf{v}_2 \\neq 0$, so they are not perpendicular."),
            "parallel": ("concept", "The direction vectors are not scalar multiples, so the lines are not parallel."),
            "coincident": ("misread", "Sharing a single point does not make two non-parallel lines identical."),
        },
        "inter_perp": {
            "skew": ("concept", "This used the same parameter $t$ for both lines and obtained an inconsistent system."),
            "inter_nonperp": ("calculation", "This found the intersection point but missed that $\\mathbf{v}_1\\cdot\\mathbf{v}_2 = 0$."),
            "parallel": ("concept", "Orthogonal direction vectors ($\\mathbf{v}_1\\cdot\\mathbf{v}_2 = 0$) are perpendicular, not parallel."),
            "coincident": ("misread", "Perpendicular lines meet at only one point and cannot be identical."),
        },
        "parallel": {
            "coincident": ("concept", "This checked only that the direction vectors are parallel without testing whether $P_2$ lies on $L_1$."),
            "skew": ("concept", "Finding no intersection does not make two lines skew when their direction vectors are parallel."),
            "inter_nonperp": ("algebra", "A sign error while testing $L_1(t) = L_2(s)$ falsely suggested an intersection."),
            "inter_perp": ("concept", "Parallel nonzero vectors cannot be perpendicular."),
        },
        "coincident": {
            "parallel": ("concept", "Seeing different base points does not mean parallel lines are distinct; $P_2$ lies on $L_1$."),
            "inter_nonperp": ("concept", "This found one shared point without noticing that the direction vectors are parallel."),
            "skew": ("concept", "Skew lines are never parallel, but these direction vectors are scalar multiples of each other."),
            "inter_perp": ("misread", "Proportional direction vectors are parallel, not perpendicular."),
        },
    }

    other_keys = [k for k in labels if k != case]
    opt_keys = [case, *other_keys]

    def check():
        r_dir = sp.Matrix.hstack(v1, v2).rank()
        r_aug = sp.Matrix.hstack(v1, v2, P2 - P1).rank()
        dot = v1.dot(v2)
        truth = {
            "skew": r_dir == 2 and r_aug == 3,
            "inter_perp": r_dir == 2 and r_aug == 2 and dot == 0,
            "inter_nonperp": r_dir == 2 and r_aug == 2 and dot != 0,
            "parallel": r_dir == 1 and r_aug == 2,
            "coincident": r_dir == 1 and r_aug == 1,
        }
        return [truth[k] for k in opt_keys]

    sol_steps = [
        rf"Direction vectors are $\mathbf{{v}}_1 = {vec(v1)}$ and $\mathbf{{v}}_2 = {vec(v2)}$.",
    ]
    if case in ("parallel", "coincident"):
        k_tex = {1: "", -1: "-"}.get(k, tex(k))
        sol_steps.append(rf"$\mathbf{{v}}_2 = {k_tex}\mathbf{{v}}_1$, so the lines are parallel or identical.")
        if case == "coincident":
            sol_steps.append(rf"The point ${_fmt_pt(P2, 'P_2')}$ of $L_2$ is $\mathbf{{r}}_1({tex(m)})$. Since $P_2$ lies on $L_1$, every point of $L_2$ lies on $L_1$. {labels[case]}")
        else:
            t_vals = ", ".join(tex(sp.Rational(int(P2[i] - P1[i]), int(v1[i]))) for i in range(3))
            sol_steps.append(rf"Take ${_fmt_pt(P2, 'P_2')}$ on $L_2$. Solving $\mathbf{{r}}_1(t) = P_2$ in the $x$-, $y$- and $z$-coordinates gives $t = {t_vals}$ respectively. These values are not all equal, so $P_2$ is not on $L_1$. {labels[case]}")
    elif case == "skew":
        sol_steps.append(r"The direction vectors are not scalar multiples, so the lines are not parallel.")
        sol_steps.append(rf"Solving the $x$- and $y$-equations of $L_1(t) = L_2(s)$ gives $t = {t0}, s = {s0}$. Then $z_1 = {tex(M[2])}$ but $z_2 = {tex(M[2] + dz)}$, so the $z$-equation fails and the lines do not meet. {labels[case]}")
    else:
        sol_steps.append(rf"Solving the $x$-, $y$- and $z$-equations of $L_1(t) = L_2(s)$ gives $t = {t0}, s = {s0}$, which satisfies all three, so both lines pass through ${_fmt_pt(M)}$.")
        sol_steps.append(rf"Their dot product is $\mathbf{{v}}_1\cdot\mathbf{{v}}_2 = {tex(v1.dot(v2))}$. {labels[case]}")

    return Q(
        stem=(
            rf"Consider the two lines in space $L_1: {_fmt_line_vec(P1, v1, 't', r'\mathbf{r}_1')}$ "
            rf"and $L_2: {_fmt_line_vec(P2, v2, 's', r'\mathbf{r}_2')}$. "
            "Which statement accurately describes their relationship?"
        ),
        answer=labels[case],
        distractors=[(labels[k], reasons[case][k][0], reasons[case][k][1]) for k in other_keys],
        solution=sol_steps,
        idea="First test whether the direction vectors are parallel; if not, solve for independent parameters $t$ and $s$ in all three coordinates, then check $\\mathbf{v}_1\\cdot\\mathbf{v}_2$.",
        hints=[
            "Check first whether the direction vectors are scalar multiples of each other.",
            "When testing for intersection, use two different parameters $t$ and $s$ and verify all three coordinate equations.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 5. Level 2 | line-plane-relations | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.distance_point_plane", ["line-plane-relations", "planes", "projection"], 2, "compute", 85,
        "Shortest distance from a point to a plane")
def distance_point_plane(rng):
    base_normals = [
        (1, 2, 2), (2, 3, 6), (3, 4, 0), (1, 1, 2), (1, 2, 3), (1, 1, 1), (1, 1, 3),
    ]
    while True:
        bn = sp.Matrix(rng.choice(base_normals))
        (n,) = _signed_perm(rng, [bn])
        n = _prim_vec(n, pos_lead=True)
        P = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        d = nz(rng, -9, 9)
        if P.is_zero_matrix or P.dot(P) == n.dot(n):
            continue
        num = abs(int(n.dot(P) - d))
        num_plus = abs(int(n.dot(P) + d))
        if num == 0 or num_plus == 0 or num == num_plus:
            continue

        norm_n = sp.sqrt(n.dot(n))
        ans = sp.simplify(sp.Integer(num) / norm_n)
        d1 = sp.simplify(sp.Integer(num_plus) / norm_n)
        d2 = sp.Rational(num, int(n.dot(n)))
        d3 = sp.Integer(num)
        d4 = sp.simplify(sp.Integer(num) / sp.sqrt(P.dot(P)))
        opts = [ans, d1, d2, d3, d4]
        if _distinct_nums(opts):
            break

    # Independent check: minimize ||r - P||^2 subject to n . r = d via Lagrange multipliers
    x, y, z, lam = sp.symbols("x y z lam")
    sol = next(iter(sp.linsolve([
        2 * (x - P[0]) - lam * n[0],
        2 * (y - P[1]) - lam * n[1],
        2 * (z - P[2]) - lam * n[2],
        n[0] * x + n[1] * y + n[2] * z - d,
    ], (x, y, z, lam))))
    check_val = sp.simplify(sp.sqrt((sol[0] - P[0]) ** 2 + (sol[1] - P[1]) ** 2 + (sol[2] - P[2]) ** 2))

    return Q(
        stem=rf"Find the shortest distance from the point ${_fmt_pt(P, 'P')}$ to the plane ${_fmt_plane(n, d)}$.",
        answer=ans,
        distractors=[
            (d1, "sign", "This added the constant $d$ instead of subtracting it in $|ax_0 + by_0 + cz_0 - d|$."),
            (d2, "formula", r"This divided by $\|\mathbf{n}\|^2$ instead of $\|\mathbf{n}\|$, confusing vector and scalar projection."),
            (d3, "formula", r"This forgot to divide by the length $\|\mathbf{n}\|$ of the normal vector."),
            (d4, "concept", r"This divided by $\|P\|$ instead of the length $\|\mathbf{n}\|$ of the plane's normal vector."),
        ],
        solution=[
            rf"The plane has normal $\mathbf{{n}} = {vec(n)}$ with length $\|\mathbf{{n}}\| = {tex(norm_n)}$.",
            rf"Evaluate $|ax_0 + by_0 + cz_0 - d| = |{tex(n.dot(P))} - ({tex(d)})| = {num}$.",
            rf"The shortest distance is $D = {_frac_steps(num, norm_n, ans)}$.",
        ],
        idea="The distance from a point to a plane is the scalar projection of any vector from the plane to the point onto the plane's normal.",
        hints=[
            r"Move the plane equation to the form $ax + by + cz - d = 0$ and identify $\mathbf{n} = \langle a, b, c \rangle$.",
            r"Use $D = \frac{|ax_0 + by_0 + cz_0 - d|}{\sqrt{a^2 + b^2 + c^2}}$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 6. Level 3 | planes | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.plane_through_line_point", ["planes", "lines-space", "cross-product"], 3, "compute", 110,
        "Equation of a plane containing a line and a point")
def plane_through_line_point(rng):
    while True:
        P0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        v = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
        Qpt = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        if Qpt.is_zero_matrix:
            continue
        w = Qpt - P0
        n_raw = v.cross(w)
        if n_raw.is_zero_matrix or n_raw[1] == 0:
            continue
        n_ans, d_ans = _norm_plane(n_raw, n_raw.dot(Qpt))
        if d_ans == 0 or max(abs(int(c)) for c in n_ans) > 12:
            continue

        # D1: crosses v with Q instead of Q - P0
        n1_raw = v.cross(Qpt)
        if n1_raw.is_zero_matrix:
            continue
        p1 = _norm_plane(n1_raw, n1_raw.dot(Qpt))

        # D2: wrong sign on middle component of cross product
        n2_raw = sp.Matrix([n_raw[0], -n_raw[1], n_raw[2]])
        p2 = _norm_plane(n2_raw, n2_raw.dot(Qpt))

        # D3: uses direction v as the normal vector through Q
        p3 = _norm_plane(v, v.dot(Qpt))

        # D4: correct normal, negated RHS
        p4 = (n_ans, -d_ans)

        planes = [(n_ans, d_ans), p1, p2, p3, p4]
        # Verify distinct canonical planes and none parallel to ans with same d
        keys = [(tuple(p[0]), int(p[1])) for p in planes]
        opts = [rf"${_fmt_plane(p[0], p[1])}$" for p in planes]
        if len(set(keys)) == 5 and _distinct_strs(opts):
            break

    def check():
        # Independent check: a plane contains line L and external point Q iff it contains Q, P0, and P0 + v
        return [
            (not p[0].is_zero_matrix)
            and p[0].dot(Qpt) == p[1]
            and p[0].dot(P0) == p[1]
            and p[0].dot(P0 + v) == p[1]
            for p in planes
        ]

    return Q(
        stem=(
            rf"Which equation represents the plane that contains the line $L: {_fmt_line_vec(P0, v)}$ "
            rf"and the point ${_fmt_pt(Qpt, 'Q')}$?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"This crossed $\mathbf{v}$ with the position vector of $Q$ instead of the in-plane vector $\overrightarrow{P_0 Q} = Q - P_0$."),
            (opts[2], "sign", "This dropped the minus sign on the middle component of the cross product."),
            (opts[3], "concept", "This used the line's direction vector as the plane's normal, producing a plane perpendicular to $L$ instead of containing it."),
            (opts[4], "sign", "This found the right normal vector but reversed the sign of the constant term."),
        ],
        solution=[
            rf"The line gives the point ${_fmt_pt(P0, 'P_0')}$ and direction $\mathbf{{v}} = {vec(v)}$ in the plane.",
            rf"A second vector in the plane is $\overrightarrow{{P_0 Q}} = Q - P_0 = {vec(w)}$.",
            rf"A normal vector is $\mathbf{{n}} = \mathbf{{v}}\times\overrightarrow{{P_0 Q}} = {vec(n_raw)}$." if n_raw == n_ans else
            rf"A normal vector is $\mathbf{{v}}\times\overrightarrow{{P_0 Q}} = {vec(n_raw)}$, which is parallel to the simpler normal $\mathbf{{n}} = {vec(n_ans)}$.",
            rf"Using $Q$ gives $\mathbf{{n}}\cdot Q = {tex(d_ans)}$, so the plane is {opts[0]}.",
        ],
        idea="To build a plane from a line and an outside point, cross the line's direction with the vector joining a point on the line to the outside point.",
        hints=[
            "Read a point $P_0$ and direction vector $\\mathbf{v}$ from the line $L$.",
            r"Form a second vector $\overrightarrow{P_0 Q} = Q - P_0$ lying in the plane, then take $\mathbf{v}\times\overrightarrow{P_0 Q}$ for the normal.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. Level 3 | line-plane-relations | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.line_of_intersection", ["line-plane-relations", "planes", "lines-space"], 3, "compute", 120,
        "Line of intersection of two planes")
def line_of_intersection(rng):
    while True:
        n1 = _prim_vec([nz(rng, -3, 3), nz(rng, -3, 3), rng.randint(-3, 3)], pos_lead=True)
        n2 = _prim_vec([nz(rng, -3, 3), nz(rng, -3, 3), rng.randint(-3, 3)], pos_lead=True)
        v_raw = n1.cross(n2)
        if v_raw.is_zero_matrix or v_raw[1] == 0 or v_raw[2] == 0:
            continue
        v = _prim_vec(v_raw, pos_lead=True)
        if max(abs(int(c)) for c in v) > 9:
            continue
        P0 = sp.Matrix([rng.randint(-4, 4), rng.randint(-4, 4), 0])
        if P0.is_zero_matrix:
            continue
        d1 = n1.dot(P0)
        d2 = n2.dot(P0)
        if d1 == 0 and d2 == 0:
            continue

        # Candidates
        v_d1 = sp.Matrix([v[0], -v[1], v[2]])
        v_d2 = n1 + n2
        v_d3 = n1 - n2
        P_d4 = -P0

        cands = [(P0, v), (P0, v_d1), (P0, v_d2), (P0, v_d3), (P_d4, v)]
        if any(w.is_zero_matrix for _, w in cands):
            continue
        # Ensure none of the 4 distractors accidentally lies in both planes
        bad_dup = False
        for P_c, w_c in cands[1:]:
            if (n1.dot(P_c) == d1 and n2.dot(P_c) == d2
                    and n1.dot(w_c) == 0 and n2.dot(w_c) == 0):
                bad_dup = True
                break
        if bad_dup:
            continue

        opts = [rf"${_fmt_line_vec(P_c, w_c)}$" for P_c, w_c in cands]
        if _distinct_strs(opts):
            break

    def check():
        # Independent check: test directly whether each line lies in both planes at 3 parameter values
        out = []
        for P_c, w_c in cands:
            if w_c.is_zero_matrix:
                out.append(False)
                continue
            ok = True
            for tv in (0, 1, -2):
                pt = P_c + tv * w_c
                if n1.dot(pt) != d1 or n2.dot(pt) != d2:
                    ok = False
                    break
            out.append(ok)
        return out

    return Q(
        stem=(
            rf"Which vector equation describes the line of intersection of the two planes "
            rf"${_fmt_plane(n1, d1)}$ and ${_fmt_plane(n2, d2)}$?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "sign", "This dropped the minus sign on the middle component of $\\mathbf{n}_1\\times\\mathbf{n}_2$."),
            (opts[2], "concept", "This added the two normal vectors instead of taking their cross product."),
            (opts[3], "concept", "This subtracted the two normal vectors instead of taking their cross product."),
            (opts[4], "sign", "This found the right direction vector but negated the coordinates of the intersection point."),
        ],
        solution=[
            rf"The planes have normals $\mathbf{{n}}_1 = {vec(n1)}$ and $\mathbf{{n}}_2 = {vec(n2)}$.",
            rf"The intersection line is perpendicular to both normals, so its direction is parallel to $\mathbf{{n}}_1\times\mathbf{{n}}_2 = {vec(v_raw)}$. We take $\mathbf{{v}} = {vec(v)}$.",
            rf"Setting $z = 0$ in both plane equations gives $x = {tex(P0[0])}, y = {tex(P0[1])}$, so ${_fmt_pt(P0)}$ lies on both planes.",
            rf"Therefore a vector equation for the line is {opts[0]}.",
        ],
        idea="The line of intersection of two planes runs along the cross product of their normals and passes through any point solving both equations.",
        hints=[
            r"Since the line lies in both planes, its direction vector must be perpendicular to both $\mathbf{n}_1$ and $\mathbf{n}_2$.",
            "Find one point on the line by setting $z = 0$ and solving the remaining two-variable linear system.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Level 3 | line-plane-relations | reverse
# ---------------------------------------------------------------------------

@family("geom_lines_planes.param_line_parallel_plane", ["line-plane-relations", "dot-product"], 3, "reverse", 95,
        "Parameter making a line parallel to a plane")
def param_line_parallel_plane(rng):
    slot = rng.choice([0, 1, 2])
    others = [i for i in range(3) if i != slot]
    k_sym = sp.Symbol("k")

    while True:
        n = _prim_vec([nz(rng, -3, 3) for _ in range(3)], pos_lead=True)
        m = rng.choice([-2, -1, 1, 2])
        # Choose other two direction entries proportional to n so the "v || n" mistake is clean and exact
        v_known = {j: m * int(n[j]) for j in others}
        dot_other = sum(int(n[j]) * v_known[j] for j in others)
        if dot_other % int(n[slot]) != 0:
            continue
        k_ans = sp.Integer(-dot_other // int(n[slot]))
        if k_ans == 0 or abs(k_ans) > 12:
            continue

        P0 = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        d = nz(rng, -9, 9)
        if n.dot(P0) == d:
            continue

        # D1: sets v parallel to n instead of perpendicular
        d1 = sp.Integer(m * int(n[slot]))
        # D2: sign error when solving v . n = 0
        d2 = -k_ans
        # D3: sets v . n = d instead of 0
        d3 = sp.Rational(d - dot_other, int(n[slot]))
        # D4: forces the point at t = 1 to lie on the plane
        d4 = sp.Rational(d - int(n.dot(P0)) - dot_other, int(n[slot]))

        opts = [k_ans, d1, d2, d3, d4]
        if len(set(opts)) == 5:
            break

    v_sym = [k_sym if i == slot else sp.Integer(v_known[i]) for i in range(3)]
    line_str = _fmt_line_vec(P0, v_sym)

    # Independent check: substitute r(t) into plane equation and require f(t) to be a nonzero constant
    t_sym = sp.Symbol("t")
    f_t = sum(n[i] * (P0[i] + v_sym[i] * t_sym) for i in range(3)) - d
    k_check = sp.solve(sp.Eq(f_t.subs(t_sym, 0), f_t.subs(t_sym, 3)), k_sym)[0]
    assert f_t.subs({k_sym: k_check, t_sym: 0}) != 0

    return Q(
        stem=(
            rf"Find the value of the constant $k$ for which the line $L: {line_str}$ "
            rf"is parallel to the plane ${_fmt_plane(n, d)}$."
        ),
        answer=k_ans,
        distractors=[
            (d1, "concept", "This made the line's direction parallel to the normal vector, which makes the line perpendicular to the plane."),
            (d2, "sign", r"This dropped the minus sign when solving $\mathbf{v}\cdot\mathbf{n} = 0$."),
            (d3, "formula", rf"This set $\mathbf{{v}}\cdot\mathbf{{n}}$ equal to ${tex(d)}$, the right side of the plane equation, instead of $0$."),
            (d4, "misread", "This forced the single point at $t = 1$ to lie on the plane instead of making the line parallel to it."),
        ],
        solution=[
            rf"The line has direction $\mathbf{{v}} = {vec(v_sym)}$ and the plane has normal $\mathbf{{n}} = {vec(n)}$.",
            r"A line is parallel to a plane when its direction is perpendicular to the normal: $\mathbf{v}\cdot\mathbf{n} = 0$.",
            rf"This gives ${tex(dot_other)} + ({tex(n[slot])})k = 0$, so $k = {tex(k_ans)}$.",
            rf"Since $\mathbf{{n}}\cdot P_0 = {tex(n.dot(P0))} \neq {tex(d)}$, the line does not lie in the plane and is strictly parallel to it.",
        ],
        idea="A line is parallel to a plane when its direction vector is perpendicular to the plane's normal vector ($\\mathbf{v}\\cdot\\mathbf{n}=0$).",
        hints=[
            "Think about the angle between a line parallel to a plane and the plane's normal vector.",
            r"Write the orthogonality condition $\mathbf{v}\cdot\mathbf{n} = 0$ and solve for $k$.",
        ],
        check=k_check,
    )


# ---------------------------------------------------------------------------
# 9. Level 3 | lines-space | find-error
# ---------------------------------------------------------------------------

@family("geom_lines_planes.find_error_two_lines", ["lines-space"], 3, "find-error", 100,
        "Spotting the error in a two-line intersection argument")
def find_error_two_lines(rng):
    err_case = rng.choice(["same_param", "unchecked_z", "missed_parallel"])

    while True:
        if err_case == "same_param":
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            v2 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            if v1.cross(v2).is_zero_matrix or v1[0] == v2[0]:
                continue
            M = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            t0 = nz(rng, -2, 2)
            s0 = nz(rng, -2, 3)
            if t0 == s0:
                continue
            P1, P2 = M - t0 * v1, M - s0 * v2
            t_x = sp.Rational(P2[0] - P1[0], v1[0] - v2[0])
            if P1[1] + t_x * v1[1] == P2[1] + t_x * v2[1]:
                continue
            work = (
                "1. Note that the direction vectors are not scalar multiples, so $L_1$ and $L_2$ are not parallel.\n"
                "2. Set $x_1(t) = x_2(t)$, $y_1(t) = y_2(t)$, and $z_1(t) = z_2(t)$.\n"
                rf"3. Solving $x_1(t) = x_2(t)$ gives $t = {tex(t_x)}$, which does not satisfy $y_1(t) = y_2(t)$." + "\n"
                "4. Since the system has no solution, conclude that $L_1$ and $L_2$ are skew."
            )
            used_same_param, checked_z, claimed = True, True, "skew"
        elif err_case == "unchecked_z":
            v1 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            v2 = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            if v1.cross(v2).is_zero_matrix or v1[0] * v2[1] - v1[1] * v2[0] == 0:
                continue
            P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            t0, s0 = nz(rng, -2, 2), nz(rng, -2, 2)
            M = P1 + t0 * v1
            dz = nz(rng, -2, 2)
            P2 = M - s0 * v2 + sp.Matrix([0, 0, dz])
            if sp.Matrix.hstack(v1, v2, P2 - P1).rank() != 3:
                continue
            work = (
                "1. Note that the direction vectors are not scalar multiples, so $L_1$ and $L_2$ are not parallel.\n"
                rf"2. Solve $x_1(t) = x_2(s)$ and $y_1(t) = y_2(s)$ to obtain $t = {t0}$ and $s = {s0}$." + "\n"
                rf"3. Conclude that the lines intersect at ${_fmt_pt(M)}$."
            )
            used_same_param, checked_z, claimed = False, False, "intersect"
        else:  # missed_parallel
            v1 = _prim_vec([nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)])
            m = rng.choice([-2, 2])
            v2 = m * v1
            P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            P2 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
            c_inc = int(v1[1] * (P1[0] - P2[0]) - v1[0] * (P1[1] - P2[1]))
            if c_inc == 0 or (P2 - P1).cross(v1).is_zero_matrix:
                continue
            work = (
                "1. Set up $L_1(t) = L_2(s)$ using two independent parameters $t$ and $s$.\n"
                rf"2. Eliminating $t$ and $s$ from the $x$- and $y$-equations yields ${c_inc} = 0$, so the lines do not intersect." + "\n"
                "3. Conclude that because the lines do not intersect, $L_1$ and $L_2$ are skew."
            )
            used_same_param, checked_z, claimed = False, True, "skew"
        break

    opt_map = {
        "same_param": "The work uses the same parameter $t$ for both lines, but two lines can meet at different parameter values.",
        "unchecked_z": "The work declares an intersection after solving only two coordinate equations without checking the third.",
        "missed_parallel": "The work concludes that the lines are skew from non-intersection alone without checking whether their directions are parallel.",
        "zero_dir": "One of the direction vectors is the zero vector, so the equations do not define two lines.",
        "no_error": "The student's steps and conclusion are completely valid.",
    }
    other_keys = [k for k in opt_map if k != err_case]
    opt_keys = [err_case, *other_keys]

    def check():
        t_s, s_s = sp.symbols("t s")
        sol_ts = sp.linsolve([P1[i] + t_s * v1[i] - (P2[i] + s_s * v2[i]) for i in range(3)], (t_s, s_s))
        sol_tt = sp.linsolve([P1[i] + t_s * v1[i] - (P2[i] + t_s * v2[i]) for i in range(3)], (t_s,))
        sol_xy = sp.linsolve([P1[i] + t_s * v1[i] - (P2[i] + s_s * v2[i]) for i in range(2)], (t_s, s_s))
        parallel = v1.cross(v2).is_zero_matrix
        true_rel = ("parallel" if not sol_ts else "coincident") if parallel else ("intersect" if sol_ts else "skew")
        truth = {
            "same_param": used_same_param and bool(sol_ts) and (not bool(sol_tt)),
            "unchecked_z": (not checked_z) and (claimed == "intersect") and (len(sol_xy) == 1) and (not bool(sol_ts)),
            "missed_parallel": (claimed == "skew") and parallel and (not bool(sol_ts)),
            "zero_dir": v1.is_zero_matrix or v2.is_zero_matrix,
            "no_error": (claimed == true_rel) and (not used_same_param),
        }
        return [truth[k] for k in opt_keys]

    err_reasons = {
        "same_param": ("misread", "The student did use two different parameters here; the mistake is elsewhere."),
        "unchecked_z": ("misread", "The student did not claim an intersection from two equations in this solution."),
        "missed_parallel": ("misread", "The direction vectors here are not parallel, so checking parallelism would not fix the argument."),
        "zero_dir": ("misread", "Both direction vectors have nonzero components, so both equations define valid lines."),
        "no_error": ("concept", "The conclusion disagrees with the true geometric relationship between $L_1$ and $L_2$."),
    }

    if err_case == "same_param":
        sol_steps = [
            rf"With independent parameters $t$ and $s$, solving $L_1(t) = L_2(s)$ gives $t = {t0}, s = {s0}$, so the lines actually intersect at ${_fmt_pt(M)}$.",
            opt_map[err_case],
        ]
    elif err_case == "unchecked_z":
        sol_steps = [
            rf"At $t = {t0}$ and $s = {s0}$, $z_1({t0}) = {tex(P1[2] + t0 * v1[2])}$ whereas $z_2({s0}) = {tex(P2[2] + s0 * v2[2])}$, so the lines do not intersect and are skew.",
            opt_map[err_case],
        ]
    else:
        sol_steps = [
            rf"The direction vectors satisfy $\mathbf{{v}}_2 = {tex(m)}\mathbf{{v}}_1$, so the lines are parallel and distinct rather than skew.",
            opt_map[err_case],
        ]

    return Q(
        stem=(
            rf"A student investigates the lines $L_1: {_fmt_line_vec(P1, v1, 't', r'\mathbf{r}_1')}$ "
            rf"and $L_2: {_fmt_line_vec(P2, v2, 's', r'\mathbf{r}_2')}$ with the following steps:" + "\n\n"
            + work + "\n\n"
            "Which statement best identifies the flaw in the student's work?"
        ),
        answer=opt_map[err_case],
        distractors=[(opt_map[k], err_reasons[k][0], err_reasons[k][1]) for k in other_keys],
        solution=sol_steps,
        idea="To classify two lines in space: first compare direction vectors for parallelism, use independent parameters $t$ and $s$, and verify all three coordinate equations.",
        hints=[
            "Check both whether the student's method matches the rules for lines in space and whether the final claim is true.",
            "Compare the direction vectors first, and remember that intersection requires all three coordinates to match for some pair $(t, s)$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 10. Level 3 | planes | missing-info
# ---------------------------------------------------------------------------

@family("geom_lines_planes.missing_info_plane", ["planes", "cross-product"], 3, "missing-info", 95,
        "Additional condition that uniquely determines a plane")
def missing_info_plane(rng):
    scenario = rng.choice(["two_points", "point_and_dir"])

    while True:
        P = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        if scenario == "two_points":
            d = _prim_vec([nz(rng, -3, 3), rng.randint(-3, 3), nz(rng, -3, 3)])
            if d.is_zero_matrix:
                continue
            Qpt = P + d
            R_good = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
            if (R_good - P).cross(d).is_zero_matrix:
                continue
            k_col = rng.choice([-2, -1, 2, 3])
            R_col = P + k_col * d
            m_par = rng.choice([-2, 2, 3])
            w_par = m_par * d
            n_bad = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
            if n_bad.dot(d) == 0:
                continue
            n_perp_plane = _prim_vec(d, pos_lead=True)
            c_plane = nz(rng, -6, 6)

            cands = [
                ("point", R_good, rf"The plane also passes through ${_fmt_pt(R_good, 'R')}$."),
                ("point", R_col, rf"The plane also passes through ${_fmt_pt(R_col, 'R')}$."),
                ("parallel_vec", w_par, rf"The plane is parallel to the vector ${vec(w_par)}$."),
                ("normal_vec", n_bad, rf"The plane has normal vector ${vec(n_bad)}$."),
                ("perp_plane", n_perp_plane, rf"The plane is perpendicular to the plane ${_fmt_plane(n_perp_plane, c_plane)}$."),
            ]
            base_dir = d
            stem = (
                rf"A plane in space is known to pass through ${_fmt_pt(P, 'P')}$ and ${_fmt_pt(Qpt, 'Q')}$. "
                "Which additional condition uniquely determines the plane?"
            )
            d_reasons = [
                ("concept", rf"${_fmt_pt(R_col, 'R')}$ is collinear with $P$ and $Q$, so infinitely many planes still contain all three points."),
                ("concept", rf"${vec(w_par)}$ is parallel to $\overrightarrow{{PQ}}$, so it gives no second independent direction in the plane."),
                ("concept", rf"${vec(n_bad)}$ is not perpendicular to $\overrightarrow{{PQ}}$, so no plane through $P$ and $Q$ can have this normal."),
                ("concept", rf"Every plane containing $P$ and $Q$ is already perpendicular to ${_fmt_plane(n_perp_plane, c_plane)}$, leaving infinitely many planes."),
            ]
            sol_steps = [
                rf"The line $PQ$ gives one in-plane direction $\overrightarrow{{PQ}} = {vec(d)}$.",
                rf"For ${_fmt_pt(R_good, 'R')}$, $\overrightarrow{{PR}} = {vec(R_good - P)}$ is not parallel to $\overrightarrow{{PQ}}$, so $\overrightarrow{{PQ}}\times\overrightarrow{{PR}} = {vec(d.cross(R_good - P))} \neq \mathbf{{0}}$ fixes a unique normal direction.",
                rf"Thus the condition '{cands[0][2].rstrip('.')}' uniquely determines the plane.",
            ]
        else:  # point_and_dir
            u = _prim_vec([nz(rng, -3, 3), rng.randint(-3, 3), nz(rng, -3, 3)])
            if u.is_zero_matrix:
                continue
            w_good = _prim_vec([nz(rng, -3, 3) for _ in range(3)])
            if u.cross(w_good).is_zero_matrix:
                continue
            m_par = rng.choice([-2, -1, 2, 3])
            w_par = m_par * u
            k_on = rng.choice([-2, -1, 1, 2])
            Q_on = P + k_on * u
            n_bad = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
            if n_bad.dot(u) == 0:
                continue
            n_perp_plane = _prim_vec(u, pos_lead=True)
            c_plane = nz(rng, -6, 6)

            cands = [
                ("parallel_vec", w_good, rf"The plane is also parallel to the vector ${vec(w_good)}$."),
                ("parallel_vec", w_par, rf"The plane is also parallel to the vector ${vec(w_par)}$."),
                ("point", Q_on, rf"The plane also passes through ${_fmt_pt(Q_on, 'Q')}$."),
                ("normal_vec", n_bad, rf"The plane has normal vector ${vec(n_bad)}$."),
                ("perp_plane", n_perp_plane, rf"The plane is perpendicular to the plane ${_fmt_plane(n_perp_plane, c_plane)}$."),
            ]
            base_dir = u
            stem = (
                rf"A plane in space passes through ${_fmt_pt(P, 'P')}$ and is parallel to the vector $\mathbf{{u}} = {vec(u)}$. "
                "Which additional condition uniquely determines the plane?"
            )
            d_reasons = [
                ("concept", rf"${vec(w_par)}$ is a scalar multiple of $\mathbf{{u}}$, so infinitely many planes satisfy both conditions."),
                ("concept", rf"${_fmt_pt(Q_on, 'Q')}$ already lies on the line through $P$ in direction $\mathbf{{u}}$, adding no new constraint."),
                ("concept", rf"${vec(n_bad)}$ is not perpendicular to $\mathbf{{u}}$, so no plane parallel to $\mathbf{{u}}$ can have this normal."),
                ("concept", rf"Every plane parallel to $\mathbf{{u}}$ is already perpendicular to ${_fmt_plane(n_perp_plane, c_plane)}$, leaving infinitely many planes."),
            ]
            sol_steps = [
                rf"We need a second direction independent of $\mathbf{{u}} = {vec(u)}$ (or a compatible normal perpendicular to $\mathbf{{u}}$).",
                rf"Since $\mathbf{{u}}\times {vec(w_good)} = {vec(u.cross(w_good))} \neq \mathbf{{0}}$, the two vectors span the plane's directions and uniquely fix its normal.",
                rf"Thus the condition '{cands[0][2].rstrip('.')}' uniquely determines the plane.",
            ]

        opts = [c[2] for c in cands]
        if _distinct_strs(opts):
            break

    def check():
        # Independent check: verify dimension of valid normal-vector space equals 1 (and is consistent)
        out = []
        for kind, obj, _ in cands:
            if kind == "point":
                M = sp.Matrix.vstack(base_dir.T, (obj - P).T)
                out.append(len(M.nullspace()) == 1)
            elif kind in ("parallel_vec", "perp_plane"):
                M = sp.Matrix.vstack(base_dir.T, obj.T)
                out.append(len(M.nullspace()) == 1)
            else:  # normal_vec
                out.append((not obj.is_zero_matrix) and obj.dot(base_dir) == 0)
        return out

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], d_reasons[i][0], d_reasons[i][1]) for i in range(4)],
        solution=sol_steps,
        idea="A plane through a point is uniquely fixed by two non-parallel in-plane directions (their cross product gives the normal), or by one valid normal orthogonal to every in-plane direction.",
        hints=[
            "Determine what vector already lies inside (or parallel to) the plane from the given information.",
            "Check whether each option supplies a new independent direction, repeats the existing direction, or contradicts it.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. Level 4 | line-plane-relations | multi-topic
# ---------------------------------------------------------------------------

@family("geom_lines_planes.closest_point_on_plane", ["line-plane-relations", "lines-space", "planes"], 4, "multi-topic", 120,
        "Closest point on a plane to an external point")
def closest_point_on_plane(rng):
    # Integer-norm normals so every distractor is a clean exact rational tuple
    base_normals = [(1, 2, 2), (2, 1, 2), (3, 4, 0), (2, 3, 6)]

    while True:
        bn = sp.Matrix(rng.choice(base_normals))
        (n,) = _signed_perm(rng, [bn])
        n = _prim_vec(n, pos_lead=True)
        H = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        d = n.dot(H)
        if d == 0:
            continue
        k = rng.choice([-2, -1, 1, 2])
        P = H + k * n

        n2 = int(n.dot(n))
        norm_n = int(sp.sqrt(n2))
        t0 = sp.Rational(int(d - n.dot(P)), n2)  # equals -k

        ans = sp.Tuple(H[0], H[1], H[2])
        # D1: wrong sign on t0 (moves away from plane)
        d1 = sp.Tuple(*(P - t0 * n))
        # D2: reflection across plane (uses 2*t0)
        d2 = sp.Tuple(*(P + 2 * t0 * n))
        # D3: divides by ||n|| instead of ||n||^2
        t_d3 = sp.Rational(int(d - n.dot(P)), norm_n)
        d3 = sp.Tuple(*(P + t_d3 * n))
        # D4: drops d, projecting onto parallel plane through origin
        t_d4 = sp.Rational(-int(n.dot(P)), n2)
        d4 = sp.Tuple(*(P + t_d4 * n))

        opts = [ans, d1, d2, d3, d4]
        if len(set(opts)) == 5:
            break

    # Independent check: minimize (x - P0)^2 + (y - P1)^2 + (z - P2)^2 by eliminating one variable and using partial derivatives
    x, y, z = sp.symbols("x y z")
    vars_ = [x, y, z]
    elim = next(i for i in range(3) if n[i] != 0)
    free = [i for i in range(3) if i != elim]
    elim_expr = (d - sum(n[j] * vars_[j] for j in free)) / n[elim]
    coords_sub = [elim_expr if i == elim else vars_[i] for i in range(3)]
    dist2 = sum((coords_sub[i] - P[i]) ** 2 for i in range(3))
    crit = next(iter(sp.linsolve([sp.diff(dist2, vars_[free[0]]), sp.diff(dist2, vars_[free[1]])], (vars_[free[0]], vars_[free[1]]))))
    subs_map = {vars_[free[0]]: crit[0], vars_[free[1]]: crit[1]}
    check_val = sp.Tuple(*[sp.simplify(c.subs(subs_map)) for c in coords_sub])

    return Q(
        stem=rf"Find the point on the plane ${_fmt_plane(n, d)}$ that is closest to the point ${_fmt_pt(P, 'P')}$.",
        answer=ans,
        distractors=[
            (d1, "sign", "This used the opposite sign for the parameter $t$, moving away from the plane instead of toward it."),
            (d2, "concept", "This found the reflection of $P$ across the plane instead of the closest point on the plane."),
            (d3, "formula", r"This divided by $\|\mathbf{n}\|$ instead of $\|\mathbf{n}\|^2$ when solving $\mathbf{n}\cdot(P + t\mathbf{n}) = d$."),
            (d4, "formula", "This dropped the constant term $d$, finding the closest point on the parallel plane through the origin."),
        ],
        solution=[
            rf"The closest point is where the normal line through $P$ meets the plane: ${_fmt_line_vec(P, n)}$.",
            rf"Substitute into ${_fmt_plane(n, d)}$: $\mathbf{{n}}\cdot(P + t\mathbf{{n}}) = {tex(n.dot(P))} + {n2}t = {tex(d)}$, so $t = {tex(t0)}$.",
            rf"Evaluating $\mathbf{{r}}({tex(t0)})$ gives the closest point ${_fmt_pt(H)}$.",
        ],
        idea="The closest point on a plane to an external point is the intersection of the plane with the line through the point in the normal direction.",
        hints=[
            "The segment from $P$ to the closest point on the plane is perpendicular to the plane.",
            r"Write the normal line $\mathbf{r}(t) = P + t\mathbf{n}$ and substitute it into the plane equation to find $t$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 12. Level 4 | line-plane-relations | compute
# ---------------------------------------------------------------------------

@family("geom_lines_planes.angle_line_plane", ["line-plane-relations", "dot-product", "planes"], 4, "compute", 110,
        "Acute angle between a line and a plane")
def angle_line_plane(rng):
    # Pairs (v, n) with |v.n| / (||v|| ||n||) in {1/2, sqrt(3)/2}, giving acute angle pi/6 or pi/3 (never pi/4)
    pairs_pi6 = [
        ((1, 1, 0), (1, 0, 1)),
        ((1, 1, 2), (2, -1, 1)),
        ((2, 1, 1), (1, 2, -1)),
        ((1, 2, 1), (-1, 1, 2)),
    ]
    pairs_pi3 = [
        ((1, 2, 1), (1, 1, 0)),
        ((2, 1, 1), (1, 1, 0)),
        ((1, 1, 2), (1, 0, 1)),
        ((1, 2, 1), (0, 1, 1)),
    ]

    is_pi6 = rng.choice([True, False])
    bv, bn = rng.choice(pairs_pi6 if is_pi6 else pairs_pi3)
    v, n = _signed_perm(rng, [sp.Matrix(bv), sp.Matrix(bn)])
    n = _prim_vec(n, pos_lead=True)
    v = rng.choice([1, 2]) * v
    # Make v . n < 0 so forgetting absolute value in arccos gives the obtuse angle distractor
    if v.dot(n) > 0:
        v = -v

    P0 = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
    d = rng.randint(-8, 8)

    if is_pi6:
        ans = sp.pi / 6
        sin_tex = r"\frac{1}{2}"
        d1, d2, d3, d4 = sp.pi / 3, 2 * sp.pi / 3, 5 * sp.pi / 6, sp.pi / 4
        r4 = r"This confused $\sin\alpha = \frac{1}{2}$ with $\sin\alpha = \frac{\sqrt{2}}{2}$."
    else:
        ans = sp.pi / 3
        sin_tex = r"\frac{\sqrt{3}}{2}"
        d1, d2, d3, d4 = sp.pi / 6, 5 * sp.pi / 6, 2 * sp.pi / 3, sp.pi / 4
        r4 = r"This confused $\sin\alpha = \frac{\sqrt{3}}{2}$ with $\sin\alpha = \frac{\sqrt{2}}{2}$."

    # Independent check: project v orthogonally onto the plane and compute the angle between v and its projection
    v_par = v - sp.Rational(int(v.dot(n)), int(n.dot(n))) * n
    check_val = sp.simplify(sp.acos(sp.Abs(v.dot(v_par)) / (sp.sqrt(v.dot(v)) * sp.sqrt(v_par.dot(v_par)))))

    return Q(
        stem=(
            rf"Find the acute angle $\alpha \in [0, \pi/2]$ (in radians) between the line "
            rf"$L: {_fmt_line_vec(P0, v)}$ and the plane $\Pi: {_fmt_plane(n, d)}$."
        ),
        answer=ans,
        distractors=[
            (d1, "formula", r"This used $\cos\alpha = \frac{|\mathbf{v}\cdot\mathbf{n}|}{\|\mathbf{v}\|\|\mathbf{n}\|}$, which gives the angle with the normal vector instead of the plane."),
            (d2, "sign", r"This took $\arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{n}}{\|\mathbf{v}\|\|\mathbf{n}\|}\right)$ without an absolute value, giving the obtuse angle with the normal."),
            (d3, "sign", r"This gave the supplementary angle $\pi - \alpha$ rather than the acute angle in $[0, \pi/2]$."),
            (d4, "calculation", r4),
        ],
        solution=[
            rf"The line has direction $\mathbf{{v}} = {vec(v)}$ ($\|\mathbf{{v}}\| = {tex(sp.sqrt(v.dot(v)))}$) and the plane has normal $\mathbf{{n}} = {vec(n)}$ ($\|\mathbf{{n}}\| = {tex(sp.sqrt(n.dot(n)))}$).",
            rf"Compute $\mathbf{{v}}\cdot\mathbf{{n}} = {tex(v.dot(n))}$.",
            rf"The acute angle $\alpha$ between a line and a plane satisfies $\sin\alpha = \frac{{|\mathbf{{v}}\cdot\mathbf{{n}}|}}{{\|\mathbf{{v}}\|\|\mathbf{{n}}\|}} = {sin_tex}$, so $\alpha = {tex(ans)}$.",
        ],
        idea="The angle between a line and a plane is complementary to the acute angle between the line's direction and the plane's normal, so $\\sin\\alpha = \\frac{|\\mathbf{v}\\cdot\\mathbf{n}|}{\\|\\mathbf{v}\\|\\|\\mathbf{n}\\|}$.",
        hints=[
            r"First find the acute angle $\theta$ between the line's direction $\mathbf{v}$ and the plane's normal $\mathbf{n}$.",
            r"How are the angle with the normal and the angle with the plane related? Use $\alpha = \frac{\pi}{2} - \theta$, i.e., $\sin\alpha = \cos\theta$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 13. Level 4 | planes | sign-orientation
# ---------------------------------------------------------------------------

@family("geom_lines_planes.same_side_of_plane", ["planes", "line-plane-relations"], 4, "sign-orientation", 95,
        "Sides of an oriented plane and segment crossing")
def same_side_of_plane(rng):
    case = rng.choice(["opposite", "pos_side", "neg_side", "one_on"])

    while True:
        n = _prim_vec([nz(rng, -3, 3), nz(rng, -3, 3), rng.randint(-3, 3)], pos_lead=True)
        d = nz(rng, -8, 8)
        A = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        B = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        if A == B:
            continue
        fA = int(n.dot(A) - d)
        fB = int(n.dot(B) - d)
        dotA, dotB = int(n.dot(A)), int(n.dot(B))

        if case == "opposite":
            # Require dotA and dotB to have the same sign so forgetting d tricks the student
            if not (fA * fB < 0 and dotA * dotB > 0):
                continue
        elif case == "pos_side":
            if not (fA > 0 and fB > 0 and (d < 0 and dotA * dotB < 0)):
                continue
        elif case == "neg_side":
            if not (fA < 0 and fB < 0 and (d > 0 and dotA * dotB < 0)):
                continue
        else:  # one_on
            if not ((fA == 0 and fB != 0) or (fB == 0 and fA != 0)):
                continue
        break

    labels = {
        "opposite": r"$A$ and $B$ lie on opposite sides of $\Pi$, so the segment $AB$ crosses $\Pi$ at an interior point.",
        "pos_side": r"$A$ and $B$ both lie on the side of $\Pi$ toward which $\mathbf{n}$ points, so the segment $AB$ does not meet $\Pi$.",
        "neg_side": r"$A$ and $B$ both lie on the side of $\Pi$ opposite to $\mathbf{n}$, so the segment $AB$ does not meet $\Pi$.",
        "one_on": r"Exactly one of $A$ or $B$ lies on $\Pi$, so the segment $AB$ meets $\Pi$ only at an endpoint.",
        "both_on": r"Both $A$ and $B$ lie on $\Pi$, so the entire segment $AB$ lies in $\Pi$.",
    }
    other_keys = [k for k in labels if k != case]
    opt_keys = [case, *other_keys]

    # Defaults; pos_side, neg_side and opposite are reached only when one point lies on the plane
    reasons = {
        "opposite": ("orientation", "One of $\\mathbf{n}\\cdot A - d$ and $\\mathbf{n}\\cdot B - d$ is zero, so the segment meets $\\Pi$ at that endpoint, not at an interior point."),
        "pos_side": ("sign", "One of the points gives $\\mathbf{n}\\cdot P - d = 0$, so it lies on $\\Pi$ and not strictly on the side toward which $\\mathbf{n}$ points."),
        "neg_side": ("sign", "One of the points gives $\\mathbf{n}\\cdot P - d = 0$, so it lies on $\\Pi$ and not strictly on the side opposite to $\\mathbf{n}$."),
        "one_on": ("calculation", "This needs $\\mathbf{n}\\cdot P - d = 0$ at one endpoint, but it is nonzero at both $A$ and $B$."),
        "both_on": ("calculation", "At least one of the two points does not satisfy the plane equation."),
    }
    if case == "opposite":
        # n.A and n.B share a sign, so forgetting d puts both points on that side
        seen, flipped, word = ("pos_side", "neg_side", "positive") if dotA > 0 else ("neg_side", "pos_side", "negative")
        reasons[seen] = ("formula", rf"Evaluating only $\mathbf{{n}}\cdot P$ without subtracting $d$ gives {word} values for both points, hiding that they lie on opposite sides.")
        reasons[flipped] = ("sign", rf"This forgot to subtract $d$, which gives {word} values for both points, and then also read the direction of $\mathbf{{n}}$ backwards.")
    elif case == "pos_side":
        reasons["opposite"] = ("formula", "Ignoring the constant $d$ makes $\\mathbf{n}\\cdot A$ and $\\mathbf{n}\\cdot B$ have opposite signs, even though $\\mathbf{n}\\cdot P - d > 0$ for both.")
        reasons["neg_side"] = ("orientation", "When $\\mathbf{n}\\cdot P - d > 0$, the displacement from $\\Pi$ to $P$ makes an acute angle with $\\mathbf{n}$, not an obtuse one.")
    elif case == "neg_side":
        reasons["opposite"] = ("formula", "Ignoring the constant $d$ makes $\\mathbf{n}\\cdot A$ and $\\mathbf{n}\\cdot B$ have opposite signs, even though $\\mathbf{n}\\cdot P - d < 0$ for both.")
        reasons["pos_side"] = ("orientation", "When $\\mathbf{n}\\cdot P - d < 0$, the displacement from $\\Pi$ to $P$ points opposite to $\\mathbf{n}$.")

    def check():
        # Independent check: parameterize segment r(t) = (1-t)A + tB for t in [0, 1] and intersect with plane
        t_s = sp.Symbol("t")
        seg = (1 - t_s) * A + t_s * B
        sol = sp.linsolve([n.dot(seg) - d], (t_s,))
        # Find an intercept H on Pi to test half-space orientation via (M - H) . n
        k_nz = next(i for i in range(3) if n[i] != 0)
        H_int = sp.Matrix([sp.Rational(d, n[k_nz]) if i == k_nz else 0 for i in range(3)])
        M = (A + B) / 2

        if not sol:
            truth = "pos_side" if (M - H_int).dot(n) > 0 else "neg_side"
        else:
            t_val = next(iter(sol))[0]
            if t_s in t_val.free_symbols:
                truth = "both_on"
            elif 0 < t_val < 1:
                truth = "opposite"
            elif t_val == 0 or t_val == 1:
                truth = "one_on"
            else:
                truth = "pos_side" if (M - H_int).dot(n) > 0 else "neg_side"
        return [k == truth for k in opt_keys]

    return Q(
        stem=(
            rf"Consider the plane $\Pi: {_fmt_plane(n, d)}$ with normal vector $\mathbf{{n}} = {vec(n)}$, "
            rf"and the points ${_fmt_pt(A, 'A')}$ and ${_fmt_pt(B, 'B')}$. "
            "Which statement is true about $A$, $B$, and the line segment $AB$?"
        ),
        answer=labels[case],
        distractors=[(labels[k], reasons[k][0], reasons[k][1]) for k in other_keys],
        solution=[
            rf"Define $f(P) = \mathbf{{n}}\cdot P - d$. For any point $P_0$ on $\Pi$, $f(P) = \mathbf{{n}}\cdot(P - P_0)$ is positive on the side toward which $\mathbf{{n}}$ points and negative on the opposite side.",
            rf"Evaluate $f(A) = {dotA} - ({d}) = {fA}$ and $f(B) = {dotB} - ({d}) = {fB}$.",
            labels[case],
        ],
        idea="The sign of $ax + by + cz - d$ tells which side of the plane a point lies on relative to $\\mathbf{n}=\\langle a,b,c\\rangle$: positive on the $+\\mathbf{n}$ side, negative on the $-\\mathbf{n}$ side, and zero on the plane.",
        hints=[
            r"For any point $P_0$ on $\Pi$, rewrite $\mathbf{n}\cdot(P - P_0)$ as $ax + by + cz - d$.",
            r"Compare the signs of $f(A) = \mathbf{n}\cdot A - d$ and $f(B) = \mathbf{n}\cdot B - d$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 14. Level 5 | line-plane-relations | counterexample
# ---------------------------------------------------------------------------

@family("geom_lines_planes.counterexample_space", ["line-plane-relations", "lines-space", "planes"], 5, "counterexample", 115,
        "Counterexamples to false 2D-to-3D statements about lines and planes")
def counterexample_space(rng):
    claim_idx = rng.choice([0, 1, 2, 3])
    # Randomized orthogonal integer triple
    ortho_pool = [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((1, 1, 0), (1, -1, 0), (0, 0, 1)),
    ]
    base_triple = [sp.Matrix(v) for v in rng.choice(ortho_pool)]
    b1, b2, b3 = _signed_perm(rng, base_triple)
    b1 = _prim_vec(b1, pos_lead=True)
    b2 = _prim_vec(b2, pos_lead=True)
    b3 = _prim_vec(b3, pos_lead=True)

    if claim_idx == 0:
        # Claim: Two planes both perpendicular to Pi3 must be parallel (FALSE in 3D)
        c3 = nz(rng, -5, 5)
        c1 = nz(rng, -4, 4)
        c2 = nz(rng, -4, 4)
        c2_alt = c1 + rng.choice([-3, -2, 2, 3])
        while c3 in (c1, c2_alt):  # keep Pi3 distinct from the two planes parallel to it
            c3 += 1

        p_specs = [
            (_norm_plane(b1, c1), _norm_plane(b2, c2)),                         # counterexample
            (_norm_plane(b1, c1), _norm_plane(b1, c2_alt)),                     # satisfies hyp AND concl
            (_norm_plane(b1, c1), _norm_plane(b2 + b3, c2)),                    # Pi2 not perp Pi3
            (_norm_plane(b3, c1), _norm_plane(b3, c2_alt)),                     # both parallel to Pi3
            (_norm_plane(b1 + b3, c1), _norm_plane(b2 + b3, c2)),               # neither perp Pi3
        ]
        opts = [
            rf"$\Pi_1: {_fmt_plane(p[0][0], p[0][1])}$ and $\Pi_2: {_fmt_plane(p[1][0], p[1][1])}$"
            for p in p_specs
        ]
        stem = (
            rf"Consider the false claim: 'If two planes $\Pi_1$ and $\Pi_2$ are both perpendicular to the plane "
            rf"$\Pi_3: {_fmt_plane(b3, c3)}$, then $\Pi_1$ and $\Pi_2$ must be parallel.' "
            "Which pair of planes is a valid counterexample to this claim?"
        )
        d_reasons = [
            ("concept", "These planes are both perpendicular to $\\Pi_3$, but they are parallel, so they satisfy the conclusion instead of disproving it."),
            ("concept", "Here $\\Pi_2$ is not perpendicular to $\\Pi_3$, so the pair fails the hypothesis of the claim."),
            ("concept", "Both planes are parallel to $\\Pi_3$ rather than perpendicular to it, failing the hypothesis."),
            ("concept", "Neither plane is perpendicular to $\\Pi_3$, so this pair does not satisfy the hypothesis."),
        ]
        sol_steps = [
            rf"A counterexample must satisfy $\mathbf{{n}}_1\cdot\mathbf{{n}}_3 = 0$ and $\mathbf{{n}}_2\cdot\mathbf{{n}}_3 = 0$ with $\mathbf{{n}}_3 = {vec(b3)}$, while $\mathbf{{n}}_1$ and $\mathbf{{n}}_2$ are not parallel.",
            rf"For {opts[0]}, both normals are orthogonal to ${vec(b3)}$ yet $\mathbf{{n}}_1\times\mathbf{{n}}_2 \neq \mathbf{{0}}$, so the planes intersect instead of being parallel.",
        ]

        def check():
            return [
                p[0][0].dot(b3) == 0 and p[1][0].dot(b3) == 0 and (not p[0][0].cross(p[1][0]).is_zero_matrix)
                for p in p_specs
            ]

    elif claim_idx == 1:
        # Claim: If line L has direction perpendicular to u (parallel to Pi), then L is perpendicular to Pi (FALSE)
        c_pi = nz(rng, -5, 5)
        u = b1
        n_pi = b3
        P_base = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        l_specs = [
            (P_base, b2),           # v . u = 0, v not parallel to n_pi (counterexample)
            (P_base, n_pi),         # v . u = 0 AND v || n_pi (satisfies conclusion)
            (P_base, u),            # v . u != 0 (fails hypothesis)
            (P_base, u + n_pi),     # v . u != 0 (fails hypothesis)
            (P_base, u + b2),       # v . u != 0 (fails hypothesis)
        ]
        opts = [rf"${_fmt_line_vec(P_c, v_c)}$" for P_c, v_c in l_specs]
        stem = (
            rf"Let $\Pi$ be the plane ${_fmt_plane(n_pi, c_pi)}$ and let $\mathbf{{u}} = {vec(u)}$ (which is parallel to $\Pi$). "
            r"Consider the false claim: 'If a line $L$ has direction vector perpendicular to $\mathbf{u}$, then $L$ must be perpendicular to $\Pi$.' "
            "Which line $L$ is a valid counterexample?"
        )
        d_reasons = [
            ("concept", "This line is perpendicular to both $\\mathbf{u}$ and $\\Pi$, so it satisfies the conclusion instead of disproving it."),
            ("concept", "Its direction is parallel to $\\mathbf{u}$ rather than perpendicular to $\\mathbf{u}$, failing the hypothesis."),
            ("concept", "Its direction satisfies $\\mathbf{v}\\cdot\\mathbf{u} \\neq 0$, so it fails the hypothesis."),
            ("concept", "Its direction has a nonzero dot product with $\\mathbf{u}$, failing the hypothesis."),
        ]
        sol_steps = [
            rf"A counterexample needs $\mathbf{{v}}\cdot\mathbf{{u}} = 0$ with $\mathbf{{v}}$ not parallel to $\mathbf{{n}} = {vec(n_pi)}$.",
            rf"For {opts[0]}, $\mathbf{{v}} = {vec(b2)}$ satisfies $\mathbf{{v}}\cdot\mathbf{{u}} = 0$ and $\mathbf{{v}}\cdot\mathbf{{n}} = 0$ (so $L$ is parallel to $\Pi$ or lies in it, and is not perpendicular to it).",
        ]

        def check():
            return [
                (not v_c.is_zero_matrix) and v_c.dot(u) == 0 and (not v_c.cross(n_pi).is_zero_matrix)
                for _, v_c in l_specs
            ]

    elif claim_idx == 2:
        # Claim: If two lines in space do not intersect, they must be parallel (FALSE: skew lines)
        P0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        pair_specs = [
            (P0, b1, P0 + b3, b2),            # skew: disjoint AND non-parallel (counterexample)
            (P0, b1, P0 + b3, b1),            # parallel distinct: satisfies hyp AND concl
            (P0, b1, P0, b2),                 # intersecting at P0: fails hypothesis
            (P0, b1, P0 + b1, b1),            # coincident: fails hypothesis
            (P0, b1, P0 + b1 - b2, b2),       # intersecting at P0 + b1: fails hypothesis
        ]
        opts = [
            rf"$L_1: {_fmt_line_vec(A1, d1, 't', r'\mathbf{r}_1')}$ and $L_2: {_fmt_line_vec(A2, d2, 's', r'\mathbf{r}_2')}$"
            for A1, d1, A2, d2 in pair_specs
        ]
        stem = (
            "Consider the false claim: 'If two lines $L_1$ and $L_2$ in space do not intersect, then $L_1$ and $L_2$ must be parallel.' "
            "Which pair of lines is a valid counterexample?"
        )
        d_reasons = [
            ("concept", "These lines do not intersect, but they are parallel, so they confirm the conclusion rather than disproving it."),
            ("concept", "These lines intersect at $t = 0, s = 0$, so they fail the non-intersection hypothesis."),
            ("concept", "These two equations represent the exact same line, so they intersect at every point."),
            ("concept", "These lines intersect at $t = 1, s = 1$, failing the hypothesis that they do not intersect."),
        ]
        sol_steps = [
            "A counterexample must consist of two skew lines: non-parallel and disjoint.",
            rf"For {opts[0]}, the directions ${vec(b1)}$ and ${vec(b2)}$ are not parallel, and the offset ${vec(b3)}$ is perpendicular to both, so the lines never meet.",
        ]

        def check():
            out = []
            for A1, d1, A2, d2 in pair_specs:
                r_dir = sp.Matrix.hstack(d1, d2).rank()
                r_aug = sp.Matrix.hstack(d1, d2, A2 - A1).rank()
                out.append(r_dir == 2 and r_aug == 3)
            return out

    else:
        # Claim: If a line L is parallel to two distinct planes Pi1 and Pi2, then Pi1 and Pi2 must be parallel (FALSE)
        P0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        v = b3
        c1 = int(b1.dot(P0)) + rng.choice([-3, -2, -1, 1, 2, 3])
        c2 = int(b2.dot(P0)) + rng.choice([-3, -2, -1, 1, 2, 3])
        c2_alt = c1 + rng.choice([-3, -2, 2, 3])
        if c2_alt == int(b1.dot(P0)):
            c2_alt += 1
        p_specs = [
            (_norm_plane(b1, c1), _norm_plane(b2, c2)),               # distinct, both || L, not parallel (counterexample)
            (_norm_plane(b1, c1), _norm_plane(b1, c2_alt)),           # distinct, both || L, AND parallel (satisfies concl)
            (_norm_plane(b1, c1), _norm_plane(b2 + v, c2)),           # L not || Pi2 (fails hyp)
            (_norm_plane(v, c1), _norm_plane(b1, c2)),                # L perp Pi1 (fails hyp)
            (_norm_plane(b1 + v, c1), _norm_plane(b2 + v, c2)),       # L || neither (fails hyp)
        ]
        opts = [
            rf"$\Pi_1: {_fmt_plane(p[0][0], p[0][1])}$ and $\Pi_2: {_fmt_plane(p[1][0], p[1][1])}$"
            for p in p_specs
        ]
        stem = (
            rf"Let $L$ be the line ${_fmt_line_vec(P0, v)}$. "
            r"Consider the false claim: 'If $L$ is parallel to two distinct planes $\Pi_1$ and $\Pi_2$, then $\Pi_1$ and $\Pi_2$ must be parallel.' "
            "Which pair of planes is a valid counterexample?"
        )
        d_reasons = [
            ("concept", "Both planes are parallel to $L$, but they are also parallel to each other, so they do not disprove the claim."),
            ("concept", "Here $\\mathbf{v}\\cdot\\mathbf{n}_2 \\neq 0$, so $L$ is not parallel to $\\Pi_2$, failing the hypothesis."),
            ("concept", "Here $L$ is perpendicular to $\\Pi_1$ rather than parallel to it, failing the hypothesis."),
            ("concept", "Here $L$ is parallel to neither plane, failing the hypothesis."),
        ]
        sol_steps = [
            rf"A counterexample requires two distinct planes with normals $\mathbf{{n}}_1, \mathbf{{n}}_2$ both orthogonal to $\mathbf{{v}} = {vec(v)}$, yet not parallel to each other.",
            rf"For {opts[0]}, both normals satisfy $\mathbf{{n}}_i\cdot\mathbf{{v}} = 0$ and $\mathbf{{n}}_1\times\mathbf{{n}}_2 \neq \mathbf{{0}}$ (their line of intersection is parallel to $L$).",
        ]

        def check():
            out = []
            for (m1, d1), (m2, d2) in p_specs:
                distinct = sp.Matrix([[m1[0], m1[1], m1[2], d1], [m2[0], m2[1], m2[2], d2]]).rank() == 2
                hyp = distinct and v.dot(m1) == 0 and v.dot(m2) == 0
                not_concl = not m1.cross(m2).is_zero_matrix
                out.append(hyp and not_concl)
            return out

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], d_reasons[i][0], d_reasons[i][1]) for i in range(4)],
        solution=sol_steps,
        idea="A counterexample to an 'if P, then Q' claim must satisfy every hypothesis in P while making the conclusion Q false. In 3D, an extra dimension allows orthogonal and skew configurations impossible in 2D.",
        hints=[
            "First eliminate every choice that fails the 'if' part (the hypothesis) of the claim.",
            "Among the choices that satisfy the hypothesis, pick the one that makes the 'then' part (the conclusion) false.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. Level 5 | line-plane-relations | unfamiliar
# ---------------------------------------------------------------------------

@family("geom_lines_planes.distance_skew_lines", ["line-plane-relations", "lines-space", "cross-product"], 5, "unfamiliar", 135,
        "Shortest distance between two skew lines")
def distance_skew_lines(rng):
    while True:
        v1 = _prim_vec([rng.randint(-2, 2) for _ in range(3)])
        v2 = _prim_vec([rng.randint(-2, 2) for _ in range(3)])
        if v1.is_zero_matrix or v2.is_zero_matrix:
            continue
        n = v1.cross(v2)
        n2 = int(n.dot(n))
        if n2 <= 1 or n2 > 25:
            continue

        P1 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        P2 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        w = P2 - P1
        num = abs(int(w.dot(n)))
        if num == 0 or w.cross(n).is_zero_matrix or w.cross(v1).is_zero_matrix:
            continue

        norm_n = sp.sqrt(n2)
        ans = sp.Integer(num) / norm_n
        # D1: distance between the two given base points P1 and P2
        d1 = sp.sqrt(w.dot(w))
        # D2: divides by ||n||^2 instead of ||n||
        d2 = sp.Rational(num, n2)
        # D3: forgets to divide by ||n|| (parallelepiped volume)
        d3 = sp.Integer(num)
        # D4: distance from point P2 to line L1 (ignores direction of L2)
        c1 = w.cross(v1)
        d4 = sp.sqrt(c1.dot(c1)) / sp.sqrt(v1.dot(v1))

        raw_opts = [ans, d1, d2, d3, d4]
        if _distinct_nums(raw_opts):
            ans, d1, d2, d3, d4 = [sp.simplify(x) for x in raw_opts]
            break

    # Independent check: minimize ||(P1 + t*v1) - (P2 + s*v2)||^2 over (t, s) via partial derivatives
    t_s, s_s = sp.symbols("t s")
    diff_v = (P1 + t_s * v1) - (P2 + s_s * v2)
    g = diff_v.dot(diff_v)
    t_star, s_star = next(iter(sp.linsolve([sp.diff(g, t_s), sp.diff(g, s_s)], (t_s, s_s))))
    check_val = sp.simplify(sp.sqrt(g.subs({t_s: t_star, s_s: s_star})))

    return Q(
        stem=(
            rf"Find the shortest distance between the two skew lines "
            rf"$L_1: {_fmt_line_vec(P1, v1, 't', r'\mathbf{r}_1')}$ and "
            rf"$L_2: {_fmt_line_vec(P2, v2, 's', r'\mathbf{r}_2')}$."
        ),
        answer=ans,
        distractors=[
            (d1, "concept", "This computed the distance between the two given base points $P_1$ and $P_2$, which are not the closest points on the lines."),
            (d2, "formula", r"This divided by $\|\mathbf{v}_1\times\mathbf{v}_2\|^2$ instead of $\|\mathbf{v}_1\times\mathbf{v}_2\|$."),
            (d3, "formula", r"This computed the triple scalar product $|(P_2-P_1)\cdot(\mathbf{v}_1\times\mathbf{v}_2)|$ without dividing by $\|\mathbf{v}_1\times\mathbf{v}_2\|$."),
            (d4, "concept", "This found the distance from the single point $P_2$ to the line $L_1$, ignoring the direction of $L_2$."),
        ],
        solution=[
            rf"Both skew lines lie in parallel planes with common normal $\mathbf{{n}} = \mathbf{{v}}_1\times\mathbf{{v}}_2 = {vec(v1)}\times{vec(v2)} = {vec(n)}$ and $\|\mathbf{{n}}\| = {tex(norm_n)}$.",
            rf"The connecting vector between base points is $\overrightarrow{{P_1 P_2}} = P_2 - P_1 = {vec(w)}$.",
            rf"Projecting $\overrightarrow{{P_1 P_2}}$ onto $\mathbf{{n}}$ gives $D = \frac{{|\overrightarrow{{P_1 P_2}}\cdot\mathbf{{n}}|}}{{\|\mathbf{{n}}\|}} = {_frac_steps(num, norm_n, ans)}$.",
        ],
        idea="Two skew lines sit inside a unique pair of parallel planes with normal $\\mathbf{v}_1\\times\\mathbf{v}_2$, so their shortest distance is the scalar projection of $P_2 - P_1$ onto $\\mathbf{v}_1\\times\\mathbf{v}_2$.",
        hints=[
            "Any two skew lines lie in two parallel planes; what vector is normal to both planes?",
            r"Take $\mathbf{n} = \mathbf{v}_1\times\mathbf{v}_2$ and find the scalar projection of $P_2 - P_1$ onto $\mathbf{n}$.",
        ],
        check=check_val,
    )
