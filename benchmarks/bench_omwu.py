"""Benchmarks for omwu-lab: dimension-dependent best-iterate convergence
of OMWU (arXiv:2612.26146v2).  Pure standard library; run from repo root:

    python3 benchmarks/bench_omwu.py

15 tables.  Reference exponents from the paper: p_2 = 1/2,
1/28 <= p_3 <= 1/3, relay exponent 2^{-(k+1)} halving every seven
actions, average iterate O(1/T), random/last iterate Theta_d(1).
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omwu_lab.core import (
    adversary_search,
    core2,
    cyclic_game,
    duality_gap,
    equilibria,
    fit_loglog_slope,
    random_game,
    relay_exponent,
    run_dynamics,
    witness3,
    witness_horizon,
)

ETA = 0.003  # <= 1/320, the paper's Figure 1/2 step size


def table(title):
    print(f"\n== {title} ==")


def main():
    t_start = time.time()

    # 1. Witness structure -------------------------------------------------
    table("1. 3x3 witness structure (Eq. 8): eps, delta, horizons, oracle")
    print(f"{'L':>5} {'eps':>10} {'delta':>10} {'T_L':>12} {'t0':>9} "
          f"{'tM':>12} {'t1':>12} {'A33':>7} {'gap(eq)':>9} {'#eq':>4}")
    for L in (3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 12.0):
        A, eps, delta, xs, ys = witness3(L)
        hz = witness_horizon(L, ETA)
        neq = len(equilibria(A)) if L <= 5 else -1
        print(f"{L:5.1f} {eps:10.3e} {delta:10.3e} {hz['T_L']:12d} "
              f"{hz['t0']:9d} {hz['tM']:12d} {hz['t1']:12d} {A[2][2]:7.4f} "
              f"{duality_gap(A, xs, ys):9.1e} {neq:4d}")

    # 2. Finite-horizon stress sweep (paper Figure 2b protocol) ------------
    table("2. Witness stress sweep T = 0.2/(eta eps delta) = 400 x T_L unrounded")
    print(f"{'L':>5} {'T':>9} {'best':>10} {'best/(eps/200)':>14} {'t_best':>9} "
          f"{'mean':>10} {'avg':>10} {'s_min':>8} {'cross':>9}")
    sweep = {}
    Ts, bests = [], []
    for L in (3.0, 3.5, 4.0, 4.5):
        A, eps, delta, xs, ys = witness3(L)
        T = int(0.2 / (ETA * eps * delta))
        hz = witness_horizon(L, ETA)
        diag = dict(a=0.1, eps=eps, t0=hz["t0"], t1=min(hz["t1"], T))
        r = run_dynamics(A, ETA, T, diag=diag,
                         checkpoints=(10_000, 50_000, 200_000) if T > 200_000
                         else ())
        sweep[L] = (A, eps, delta, T, r)
        Ts.append(T)
        bests.append(r["best"])
        print(f"{L:5.1f} {T:9d} {r['best']:10.3e} {r['best'] / (eps / 200):14.2f} "
              f"{r['best_t']:9d} {r['mean']:10.3e} {r['avg_gap']:10.3e} "
              f"{r['diag']['s_min']:8.1f} {str(r['diag']['cross_t']):>9}")
    print(f"log-log slope best vs T: {fit_loglog_slope(Ts, bests):.3f} "
          f"(reference -1/3 for (T log T)^-1/3, -1/2 refuted)")

    # 3. Figure 1 replication at L = 5 --------------------------------------
    table("3. Figure 1 replication: L=5, eta=0.003, T=2,000,000")
    A5, eps5, delta5, xs5, ys5 = witness3(5.0)
    hz5 = witness_horizon(5.0, ETA)
    diag5 = dict(a=0.1, eps=eps5, t0=hz5["t0"], t1=2_000_000)
    r5 = run_dynamics(A5, ETA, 2_000_000, diag=diag5,
                      checkpoints=(10_000, 50_000, 200_000, 1_000_000,
                                   2_000_000))
    d5 = r5["diag"]
    print(f"best gap {r5['best']:.4e} at t={r5['best_t']} "
          f"(paper: 2.17e-4 at 869141; {r5['best'] / (eps5 / 200):.2f}x eps/200)")
    print(f"s_min {d5['s_min']:.1f} (paper ~ -470); "
          f"y3 crosses eps at t={d5['cross_t']} (paper 869142)")
    print(f"H min overall {d5['h_min_all']:.3f} (paper: stays above 0.299); "
          f"H min on [t0,T] {d5['h_min_window']:.3f} (proof floor 0.14)")
    print(f"min |X|+|Y| on window {d5['dev_min_window']:.4f} (proof: > 0.05)")
    print(f"last {r5['last']:.3e}  mean(random) {r5['mean']:.3e}  "
          f"avg-iterate {r5['avg_gap']:.3e}")

    # 4. Methods at L = 5 (paper Figure 2a protocol) ------------------------
    table("4. Methods on witness L=5, T=2,000,000, eta=0.003")
    print(f"{'method':>14} {'best':>10} {'t_best':>9} {'last':>10} "
          f"{'mean':>10} {'avg':>10} {'s_min':>8}")
    print(f"{'omwu':>14} {r5['best']:10.3e} {r5['best_t']:9d} {r5['last']:10.3e} "
          f"{r5['mean']:10.3e} {r5['avg_gap']:10.3e} {d5['s_min']:8.1f}")
    for meth, kw in (("rg", {}), ("omwu_restart", dict(restart_period=100_000))):
        r = run_dynamics(A5, ETA, 2_000_000, method=meth, diag=diag5, **kw)
        print(f"{meth:>14} {r['best']:10.3e} {r['best_t']:9d} {r['last']:10.3e} "
              f"{r['mean']:10.3e} {r['avg_gap']:10.3e} {r['diag']['s_min']:8.1f}")
    print("(paper: reflected gradient best drops 3.2x below OMWU)")

    # 5. All methods at L = 4 ------------------------------------------------
    table("5. All methods on witness L=4, T=271257, eta=0.003")
    A4, eps4, delta4, T4, r4 = sweep[4.0]
    hz4 = witness_horizon(4.0, ETA)
    diag4 = dict(a=0.1, eps=eps4, t0=hz4["t0"], t1=T4)
    print(f"{'method':>14} {'best':>10} {'t_best':>9} {'last':>10} "
          f"{'mean':>10} {'avg':>10}")
    print(f"{'omwu':>14} {r4['best']:10.3e} {r4['best_t']:9d} {r4['last']:10.3e} "
          f"{r4['mean']:10.3e} {r4['avg_gap']:10.3e}")
    for meth, kw in (("mwu", {}), ("ogda", {}), ("rg", {}),
                     ("omwu_restart", dict(restart_period=50_000))):
        r = run_dynamics(A4, ETA, T4, method=meth, diag=diag4, **kw)
        print(f"{meth:>14} {r['best']:10.3e} {r['best_t']:9d} {r['last']:10.3e} "
              f"{r['mean']:10.3e} {r['avg_gap']:10.3e}")
    print("(OGDA and reflected gradient coincide on bilinear games: "
          "F(2x-x_prev) = 2F(x)-F(x_prev))")

    # 6. Step-size sweep ------------------------------------------------------
    table("6. Step-size sweep, witness L=4, T=271257")
    print(f"{'eta':>8} {'best':>10} {'t_best':>9} {'mean':>10} {'avg':>10} {'last':>10}")
    for eta in (0.0005, 0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5):
        r = r4 if eta == ETA else run_dynamics(A4, eta, T4)
        print(f"{eta:8.4f} {r['best']:10.3e} {r['best_t']:9d} {r['mean']:10.3e} "
              f"{r['avg_gap']:10.3e} {r['last']:10.3e}")

    # 7. 2x2 core vs 3x3 witness ---------------------------------------------
    table("7. 2x2 core (eps term only) vs 3x3 witness, same eps, eta=0.003")
    print(f"{'L':>5} {'t':>9} {'core2 best':>11} {'witness best':>12} "
          f"{'core2 mean':>11} {'witness mean':>12}")
    for L in (4.0, 5.0):
        A, eps, delta, xs, ys = witness3(L)
        ck = (10_000, 50_000, 200_000, 1_000_000)
        r2 = run_dynamics(core2(eps), ETA, 1_000_000, checkpoints=ck)
        rw = sweep[4.0][4] if L == 4.0 else r5
        for t in ck:
            if t not in rw["checkpoints"]:
                continue
            print(f"{L:5.1f} {t:9d} {r2['checkpoints'][t]['best']:11.3e} "
                  f"{rw['checkpoints'][t]['best']:12.3e} "
                  f"{r2['checkpoints'][t]['mean']:11.3e} "
                  f"{rw['checkpoints'][t]['mean']:12.3e}")

    # 8. Cyclic games by dimension -------------------------------------------
    table("8. Cyclic games, perturbed init (uniform init = equilibrium), "
          "eta=0.05, T=20000")
    print(f"{'d':>4} {'best@2k':>10} {'best@20k':>10} {'last':>10} "
          f"{'mean':>10} {'avg':>10}")
    for d in (2, 3, 4, 5, 6, 8, 10):
        from omwu_lab.core import softmax_from_log
        p0 = softmax_from_log([0.8 * math.sin(2 * math.pi * i / d)
                               for i in range(d)])
        q0 = softmax_from_log([0.8 * math.cos(2 * math.pi * i / d)
                               for i in range(d)])
        r = run_dynamics(cyclic_game(d), 0.05, 20_000, p0=p0, q0=q0,
                         checkpoints=(2_000, 20_000))
        print(f"{d:4d} {r['checkpoints'][2000]['best']:10.4f} {r['best']:10.4f} "
              f"{r['last']:10.4f} {r['mean']:10.4f} {r['avg_gap']:10.5f}")

    # 9. Random games by dimension -------------------------------------------
    table("9. Random games in [-1,1]^dxd, eta=0.05, T=20000, 8 seeds (means)")
    print(f"{'d':>4} {'best':>10} {'max best':>10} {'last':>10} "
          f"{'mean':>10} {'avg':>10}")
    for d in (2, 3, 4, 6, 8):
        bs, ls, ms, avs = [], [], [], []
        for s in range(8):
            rng = random.Random(1000 + s)
            r = run_dynamics(random_game(d, rng), 0.05, 20_000)
            bs.append(r["best"]); ls.append(r["last"])
            ms.append(r["mean"]); avs.append(r["avg_gap"])
        f = lambda v: sum(v) / len(v)
        print(f"{d:4d} {f(bs):10.4f} {max(bs):10.4f} {f(ls):10.4f} "
              f"{f(ms):10.4f} {f(avs):10.5f}")

    # 10. Adversary search: worst-case best gap by dimension -----------------
    table("10. Adversary search max best-gap, eta=0.05 (40 evals per cell)")
    print(f"{'d':>4} {'T=1000':>10} {'T=4000':>10} {'T=16000':>10} {'slope':>8}")
    for d in (2, 3, 4):
        gaps = []
        for T in (1_000, 4_000, 16_000):
            rng = random.Random(100 + d)
            _, g, _ = adversary_search(d, T, 0.05, rng,
                                       n_random=20, n_hill=20)
            gaps.append(g)
        slope = fit_loglog_slope([1_000, 4_000, 16_000], gaps)
        print(f"{d:4d} {gaps[0]:10.4f} {gaps[1]:10.4f} {gaps[2]:10.4f} "
              f"{slope:8.3f}")

    # 11. Boundary / singular games ------------------------------------------
    table("11. Boundary and singular games, eta=0.05, T=20000")
    games = {
        "dominated": [[0.0, 1.0, 0.5], [2.0, 3.0, 2.5], [0.5, 0.0, 1.0]],
        "zero": [[0.0] * 3 for _ in range(3)],
        "constant_rows": [[0.3, -0.2, 0.1]] * 3,
        "duplicate_action": [[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0],
                             [-1.0, 0.0, 1.0]],
        "pure_eq": [[-1.0, 1.0], [1.0, 1.0]],
    }
    print(f"{'game':>18} {'#eq':>4} {'best@2k':>10} {'best@20k':>10} "
          f"{'mean':>10} {'avg':>10} {'last':>10}")
    for name, A in games.items():
        r = run_dynamics(A, 0.05, 20_000, checkpoints=(2_000, 20_000))
        print(f"{name:>18} {len(equilibria(A)):4d} "
              f"{r['checkpoints'][2000]['best']:10.3e} {r['best']:10.3e} "
              f"{r['mean']:10.3e} {r['avg_gap']:10.3e} {r['last']:10.3e}")

    # 12. Initialisation sensitivity -----------------------------------------
    table("12. Initialisation sensitivity, witness L=4, eta=0.003, T=100000")
    A, eps, delta, xs, ys = witness3(4.0)
    inits = {
        "uniform": (None, None),
        "equilibrium": (xs, ys),
        "near_eq": ([0.11, 0.87, 0.02], [0.11, 0.87, 0.02]),
        "cornerish": ([0.98, 0.01, 0.01], [0.01, 0.98, 0.01]),
        "x3_heavy": ([0.1, 0.1, 0.8], [0.1, 0.1, 0.8]),
    }
    print(f"{'init':>14} {'best':>10} {'t_best':>9} {'mean':>10} {'avg':>10}")
    for name, (p0, q0) in inits.items():
        r = run_dynamics(A, ETA, 100_000, p0=p0, q0=q0)
        print(f"{name:>14} {r['best']:10.3e} {r['best_t']:9d} "
              f"{r['mean']:10.3e} {r['avg_gap']:10.3e}")

    # 13. Relay exponent table -------------------------------------------------
    table("13. Relay exponent 2^{-(k+1)} by dimension (Theorem 2)")
    print(f"{'d':>4} {'k':>4} {'relay exp':>10} {'cap from Thm1':>14}")
    for d in (2, 3, 4, 5, 6, 9, 10, 11, 17, 18, 24, 25, 32, 39):
        k, e = relay_exponent(d)
        cap = "1/2" if d == 2 else "1/3"
        print(f"{d:4d} {k:4d} {e:10.5f} {cap:>14}")
    print("p_2 = 1/2; 1/28 <= p_3 <= 1/3; "
          "2^{-O(d^2 log d)} <= p_d <= 2^{-Omega(d)}")

    # 14. Selection rules over horizon (witness L=5 checkpoints) -------------
    table("14. Selection rules vs horizon, witness L=5 (best/mean/last/avg)")
    print(f"{'T':>10} {'best':>10} {'mean(random)':>12} {'last':>10} {'avg':>10}")
    for t in (10_000, 50_000, 200_000, 1_000_000, 2_000_000):
        c = r5["checkpoints"][t]
        print(f"{t:10d} {c['best']:10.3e} {c['mean']:12.3e} {c['last']:10.3e} "
              f"{c['avg_gap']:10.3e}")
    ck = [10_000, 50_000, 200_000, 1_000_000, 2_000_000]
    print("slopes: best "
          f"{fit_loglog_slope(ck, [r5['checkpoints'][t]['best'] for t in ck]):.3f}, "
          "mean "
          f"{fit_loglog_slope(ck, [r5['checkpoints'][t]['mean'] for t in ck]):.3f}, "
          "avg "
          f"{fit_loglog_slope(ck, [r5['checkpoints'][t]['avg_gap'] for t in ck]):.3f}"
          "  (paper: avg O(1/T), random Theta(1))")

    # 15. Reference curves ------------------------------------------------------
    table("15. Reference rate curves at horizon T")
    print(f"{'T':>12} {'T^-1/2':>10} {'(T log T)^-1/3':>14} {'T^-1/28':>10} "
          f"{'1/T':>10}")
    for T in (10**3, 10**4, 10**5, 10**6, 10**7, 10**9, 10**12):
        print(f"{T:12d} {T ** -0.5:10.3e} {(T * math.log(T)) ** (-1 / 3):14.3e} "
              f"{T ** (-1 / 28):10.3f} {1 / T:10.3e}")

    print(f"\ntotal {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
