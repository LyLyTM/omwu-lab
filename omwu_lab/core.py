"""Toy-scale simulation of dimension-dependent best-iterate convergence of
Optimistic Multiplicative Weights Update (OMWU) in two-player zero-sum
matrix games, following Zhen Zou, "Dimension-Dependent Best-Iterate
Convergence of Optimistic Multiplicative Weights" (arXiv:2612.26146v2).

Conventions (the paper's): the row player minimises and the column player
maximises p^T A q over the simplices; the duality gap is

    G(p, q) = max_j (A^T p)_j - min_i (A q)_i          (Eq. 1)

Both players start from the repeated uniform strategy
p_{-1} = p_0 = uniform, q_{-1} = q_0 = uniform and update (Eq. 2)

    p_{t+1} ~ p_t * exp(-eta * A (2 q_t - q_{t-1}))
    q_{t+1} ~ q_t * exp(+eta * A^T (2 p_t - p_{t-1}))

The entropic state is kept in log-probability space, so the deep
"log-pit" of the 3x3 witness (log-ratio below -469 at L = 5) is tracked
exactly instead of underflowing to zero in probability space.

Pure standard library only.
"""

import math
import random
from itertools import combinations
from operator import mul

__all__ = [
    "duality_gap",
    "game_value_bounds",
    "softmax_from_log",
    "project_simplex",
    "run_dynamics",
    "witness3",
    "witness_horizon",
    "core2",
    "cyclic_game",
    "random_game",
    "equilibria",
    "bernoulli_kl",
    "fit_loglog_slope",
    "relay_exponent",
    "adversary_search",
]


# --------------------------------------------------------------------------
# Basic game quantities
# --------------------------------------------------------------------------

def _rows_cols(A):
    rows = [tuple(r) for r in A]
    m = len(rows)
    n = len(rows[0])
    cols = [tuple(rows[i][j] for i in range(m)) for j in range(n)]
    return rows, cols


def duality_gap(A, p, q):
    """G(p, q) = max_j (A^T p)_j - min_i (A q)_i  (Eq. 1 of the paper)."""
    rows, cols = _rows_cols(A)
    return max(sum(map(mul, c, p)) for c in cols) - min(
        sum(map(mul, r, q)) for r in rows
    )


def game_value_bounds(A, p, q):
    """(min_i (A q)_i, max_j (A^T p)_j): the value lies between them."""
    rows, cols = _rows_cols(A)
    return (
        min(sum(map(mul, r, q)) for r in rows),
        max(sum(map(mul, c, p)) for c in cols),
    )


def softmax_from_log(lp):
    mx = max(lp)
    ex = [math.exp(v - mx) for v in lp]
    s = sum(ex)
    return [v / s for v in ex]


def project_simplex(v):
    """Euclidean projection onto the probability simplex."""
    u = sorted(v, reverse=True)
    css = 0.0
    rho = 0
    for i, x in enumerate(u):
        css += x
        if x - (css - 1.0) / (i + 1) > 0:
            rho = i
    theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
    return [max(x - theta, 0.0) for x in v]


def bernoulli_kl(a, p):
    p = min(max(p, 1e-300), 1.0 - 1e-16)
    return a * math.log(a / p) + (1.0 - a) * math.log((1.0 - a) / (1.0 - p))


# --------------------------------------------------------------------------
# Dynamics: OMWU / MWU (entropic) and OGDA / reflected gradient (Euclidean)
# --------------------------------------------------------------------------

def run_dynamics(A, eta, T, method="omwu", restart_period=None,
                 p0=None, q0=None, checkpoints=(), diag=None):
    """Run T steps of a learning dynamic on game A from uniform init.

    method:
      "omwu"          optimistic multiplicative weights (Eq. 2)
      "mwu"           plain multiplicative weights (no optimism)
      "ogda"          Euclidean optimistic gradient descent-ascent
                      (two projections, extrapolated gradient)
      "rg"            single-projection reflected gradient, as in the
                      paper's Figure 2
      "omwu_restart"  OMWU reset every ``restart_period`` steps to the
                      preceding epoch average (paper's Figure 2)

    Returns a dict with best/last/mean (random-iterate) duality gaps, the
    gap of the time-averaged iterate, final strategies, per-checkpoint
    snapshots, and optional witness diagnostics.

    diag: optional dict with keys a, eps, t0, t1 for the 3x3 witness:
    tracks the log-pit depth s_t = log(x_{t,3}/x_{t,2}), the binary KL
    energy H_t = D_Ber(a||x_{t,1}) + D_Ber(a||y_{t,1}) (minimum over
    [t0, t1] and overall), the first t > t0 with y_{t,3} < eps, and the
    minimum of |x_{t,1}-a| + |y_{t,1}-a| over [t0, t1].
    """
    if method not in ("omwu", "mwu", "ogda", "rg", "omwu_restart"):
        raise ValueError(method)
    rows, cols = _rows_cols(A)
    m, n = len(rows), len(cols)
    p = list(p0) if p0 is not None else [1.0 / m] * m
    q = list(q0) if q0 is not None else [1.0 / n] * n
    pp, pq = p[:], q[:]
    entropic = method in ("omwu", "mwu", "omwu_restart")
    if entropic:
        lp = [math.log(max(v, 1e-300)) for v in p]
        lq = [math.log(max(v, 1e-300)) for v in q]
    if method == "omwu_restart" and not restart_period:
        raise ValueError("omwu_restart needs restart_period")

    exp = math.exp
    best, best_t = math.inf, 0
    gap_sum = 0.0
    sp, sq = [0.0] * m, [0.0] * n          # cumulative sums (average iterate)
    ep_sum, eq_sum, epoch_len = [0.0] * m, [0.0] * n, 0
    ckpt = {}
    want = set(checkpoints)
    g = duality_gap(A, p, q)

    d = diag or {}
    s_min = math.inf
    h_min_window = math.inf
    h_min_all = math.inf
    dev_min_window = math.inf
    cross_t = None

    for t in range(1, T + 1):
        if method in ("omwu", "omwu_restart", "ogda", "rg"):
            eq = [2.0 * q[j] - pq[j] for j in range(n)]
            ep = [2.0 * p[i] - pp[i] for i in range(m)]
        else:  # mwu
            eq, ep = q, p
        if entropic:
            lp = [lp[i] - eta * sum(map(mul, rows[i], eq)) for i in range(m)]
            lq = [lq[j] + eta * sum(map(mul, cols[j], ep)) for j in range(n)]
            new_p = softmax_from_log(lp)
            new_q = softmax_from_log(lq)
        else:
            new_p = project_simplex(
                [p[i] - eta * sum(map(mul, rows[i], eq)) for i in range(m)])
            new_q = project_simplex(
                [q[j] + eta * sum(map(mul, cols[j], ep)) for j in range(n)])
        pp, pq = p, q
        p, q = new_p, new_q

        g = max(sum(map(mul, c, p)) for c in cols) - min(
            sum(map(mul, r, q)) for r in rows)
        if g < best:
            best, best_t = g, t
        gap_sum += g
        for i in range(m):
            sp[i] += p[i]
            ep_sum[i] += p[i]
        for j in range(n):
            sq[j] += q[j]
            eq_sum[j] += q[j]
        epoch_len += 1

        if diag and m == 3 and n == 3:
            s_t = lp[2] - lp[1] if entropic else math.log(
                max(p[2], 1e-300) / max(p[1], 1e-300))
            if s_t < s_min:
                s_min = s_t
            h_t = bernoulli_kl(d["a"], p[0]) + bernoulli_kl(d["a"], q[0])
            if h_t < h_min_all:
                h_min_all = h_t
            if d["t0"] <= t <= d["t1"]:
                if h_t < h_min_window:
                    h_min_window = h_t
                dev = abs(p[0] - d["a"]) + abs(q[0] - d["a"])
                if dev < dev_min_window:
                    dev_min_window = dev
            if cross_t is None and t > d["t0"] and q[2] < d["eps"]:
                cross_t = t

        if t in want:
            avg_p = [v / t for v in sp]
            avg_q = [v / t for v in sq]
            ckpt[t] = {
                "best": best, "best_t": best_t, "last": g,
                "mean": gap_sum / t,
                "avg_gap": duality_gap(A, avg_p, avg_q),
            }

        if method == "omwu_restart" and t % restart_period == 0 and t < T:
            p = [v / epoch_len for v in ep_sum]
            q = [v / epoch_len for v in eq_sum]
            pp, pq = p[:], q[:]
            lp = [math.log(max(v, 1e-300)) for v in p]
            lq = [math.log(max(v, 1e-300)) for v in q]
            ep_sum, eq_sum, epoch_len = [0.0] * m, [0.0] * n, 0

    avg_p = [v / T for v in sp]
    avg_q = [v / T for v in sq]
    out = {
        "best": best, "best_t": best_t, "last": g, "mean": gap_sum / T,
        "avg_gap": duality_gap(A, avg_p, avg_q),
        "avg_p": avg_p, "avg_q": avg_q, "p": p, "q": q,
        "checkpoints": ckpt,
    }
    if diag:
        out["diag"] = {
            "s_min": s_min, "h_min_window": h_min_window,
            "h_min_all": h_min_all, "dev_min_window": dev_min_window,
            "cross_t": cross_t,
        }
    return out


# --------------------------------------------------------------------------
# Games
# --------------------------------------------------------------------------

def witness3(L, a=0.1):
    """The paper's explicit 3x3 counterexample (Section 3, Eq. 8).

    With eps = e^{-L}, delta = 10 L eps^2 and U = -A (row maximises U),

        U(x, y) = eps (x_1 - a)(y_1 - a) + (x_3 - delta)(eps - y_3),

    unique fully mixed equilibrium x* = (a, 1-a-delta, delta),
    y* = (a, 1-a-eps, eps), value 0.  Theorem 1: for eta <= 1/320 every
    iterate 1 <= t <= T_L = floor(1/(2000 eta eps delta)) has duality
    gap >= eps/200, giving B^{int}_{3,3}(T) = Omega((T log T)^{-1/3}).

    Returns (A, eps, delta, x_star, y_star) with A the loss matrix.
    """
    eps = math.exp(-L)
    delta = 10.0 * L * eps * eps
    A = []
    for i in range(3):
        row = []
        for j in range(3):
            xi1 = 1.0 if i == 0 else 0.0
            yj1 = 1.0 if j == 0 else 0.0
            xi3 = 1.0 if i == 2 else 0.0
            yj3 = 1.0 if j == 2 else 0.0
            u = eps * (xi1 - a) * (yj1 - a) + (xi3 - delta) * (eps - yj3)
            row.append(-u)
        A.append(row)
    x_star = [a, 1.0 - a - delta, delta]
    y_star = [a, 1.0 - a - eps, eps]
    return A, eps, delta, x_star, y_star


def witness_horizon(L, eta):
    """T_L and the proof checkpoints t0 < tM < t1 of Theorem 1."""
    eps = math.exp(-L)
    delta = 10.0 * L * eps * eps
    return {
        "eps": eps, "delta": delta,
        "T_L": int(1.0 / (2000.0 * eta * eps * delta)),
        "t0": math.ceil(64.0 * L / eta),
        "tM": int(1.0 / (eta * delta)),
        "t1": math.ceil(4.0 * L / (eta * delta)),
    }


def core2(eps, a=0.1):
    """2x2 analogue keeping only the eps (x_1-a)(y_1-a) term of Eq. 8.

    Equilibrium (a, a) in the first coordinate; this is the part of the
    witness that, alone in 2x2, cannot defeat the best iterate
    (p_2 = 1/2 in the paper).
    """
    u = [1.0 - a, -a]
    return [[-eps * u[i] * u[j] for j in range(2)] for i in range(2)]


def cyclic_game(d, scale=1.0):
    """Skew-symmetric circulant game (rock-paper-scissors for d = 3).

    Unique fully mixed equilibrium: uniform.  A[i][j] = +scale when
    (j - i) mod d == 1 (column's action beats row's), -scale when
    (i - j) mod d == 1, else 0.  For even d the opposite action ties.
    """
    A = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            if (j - i) % d == 1:
                A[i][j] = scale
            elif (i - j) % d == 1:
                A[i][j] = -scale
    return A


def random_game(d, rng, scale=1.0, n=None):
    n = d if n is None else n
    return [[rng.uniform(-scale, scale) for _ in range(n)] for _ in range(d)]


# --------------------------------------------------------------------------
# Exact equilibrium oracle by support enumeration (small games)
# --------------------------------------------------------------------------

def _solve_linear(M, b):
    """Gaussian elimination with partial pivoting; None if singular."""
    k = len(b)
    aug = [list(M[i]) + [b[i]] for i in range(k)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(k):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col] / aug[col][col]
                for c in range(col, k + 1):
                    aug[r][c] -= f * aug[col][c]
    return [aug[i][k] / aug[i][i] for i in range(k)]


def equilibria(A, tol=1e-9):
    """All Nash equilibria found by support enumeration (exact oracle).

    For each pair of supports (I, J) solves the indifference equations
    and checks feasibility + best-response inequalities.  Returns a list
    of (p, q, value), deduplicated.  Practical for d <= 5.
    """
    m, n = len(A), len(A[0])
    found = []
    for ki in range(1, m + 1):
        for I in combinations(range(m), ki):
            for kj in range(1, n + 1):
                for J in combinations(range(n), kj):
                    # Column strategy q on J: (A q)_i equal for i in I.
                    M, b = [], []
                    for i in I[1:]:
                        M.append([A[i][j] - A[I[0]][j] for j in J])
                        b.append(0.0)
                    M.append([1.0] * kj)
                    b.append(1.0)
                    if len(M) != kj:
                        continue
                    qJ = _solve_linear(M, b)
                    if qJ is None or min(qJ) < -tol:
                        continue
                    q = [0.0] * n
                    for j, v in zip(J, qJ):
                        q[j] = max(v, 0.0)
                    # Row strategy p on I: (A^T p)_j equal for j in J.
                    M, b = [], []
                    for j in J[1:]:
                        M.append([A[i][j] - A[i][J[0]] for i in I])
                        b.append(0.0)
                    M.append([1.0] * ki)
                    b.append(1.0)
                    if len(M) != ki:
                        continue
                    pI = _solve_linear(M, b)
                    if pI is None or min(pI) < -tol:
                        continue
                    p = [0.0] * m
                    for i, v in zip(I, pI):
                        p[i] = max(v, 0.0)
                    sp, sq = sum(p), sum(q)
                    if sp <= 0 or sq <= 0:
                        continue
                    p = [v / sp for v in p]
                    q = [v / sq for v in q]
                    if duality_gap(A, p, q) > 1e-7:
                        continue
                    lo, hi = game_value_bounds(A, p, q)
                    key = (tuple(round(v, 7) for v in p),
                           tuple(round(v, 7) for v in q))
                    if key not in [f[3] for f in found]:
                        found.append((p, q, 0.5 * (lo + hi), key))
    return [(p, q, v) for p, q, v, _ in found]


# --------------------------------------------------------------------------
# Rates and adversary search
# --------------------------------------------------------------------------

def fit_loglog_slope(xs, ys):
    """Least-squares slope of log y vs log x (the empirical exponent)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den


def relay_exponent(d):
    """Lower-bound exponent 2^{-(k+1)} of Theorem 2 for d x d games.

    k = floor((d-3)/7) for odd d >= 3, floor((d-5)/7) for even d >= 6:
    each additional seven-action relay block halves the exponent.
    Returns (k, exponent); for d = 2 the optimal exponent is 1/2.
    """
    if d == 2:
        return 0, 0.5
    if d % 2 == 1:
        k = (d - 3) // 7
    else:
        k = max((d - 5) // 7, 0)
    return k, 2.0 ** (-(k + 1))


def adversary_search(d, T, eta, rng, n_random=60, n_hill=60, scale=1.0):
    """Search for a d x d game maximising OMWU's best-iterate gap at T.

    Random matrices in [-scale, scale] followed by Gaussian-perturbation
    hill climbing (clipped to the cube).  This is a lower bound on the
    worst-case quantity B^{all}_{d,d}(T; eta) of the paper.
    Returns (best_A, best_gap, n_evals).
    """
    def evaluate(A):
        return run_dynamics(A, eta, T, method="omwu")["best"]

    best_A, best_gap = None, -1.0
    evals = 0
    for _ in range(n_random):
        A = random_game(d, rng, scale)
        g = evaluate(A)
        evals += 1
        if g > best_gap:
            best_A, best_gap = A, g
    step = 0.5
    for it in range(n_hill):
        A = [[min(scale, max(-scale, best_A[i][j] + rng.gauss(0, step)))
              for j in range(d)] for i in range(d)]
        g = evaluate(A)
        evals += 1
        if g > best_gap:
            best_A, best_gap = A, g
        if (it + 1) % 20 == 0:
            step *= 0.5
    return best_A, best_gap, evals
