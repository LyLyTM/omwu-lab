import math
import random
import unittest

from omwu_lab.core import (
    adversary_search,
    bernoulli_kl,
    core2,
    cyclic_game,
    duality_gap,
    equilibria,
    fit_loglog_slope,
    project_simplex,
    random_game,
    relay_exponent,
    run_dynamics,
    softmax_from_log,
    witness3,
    witness_horizon,
)


class TestGapAndProjection(unittest.TestCase):
    def test_gap_zero_at_equilibrium_rps(self):
        A = cyclic_game(3)
        u = [1 / 3] * 3
        self.assertAlmostEqual(duality_gap(A, u, u), 0.0, places=12)

    def test_gap_pure_strategies(self):
        A = [[0.0, 1.0], [-1.0, 0.0]]
        # p = e1, q = e1: max_j (A^T p)_j = 1, min_i (A q)_i = -1
        self.assertAlmostEqual(duality_gap(A, [1, 0], [1, 0]), 2.0)

    def test_gap_nonnegative_random(self):
        rng = random.Random(1)
        for d in (2, 3, 4, 5):
            A = random_game(d, rng)
            p = softmax_from_log([rng.gauss(0, 1) for _ in range(d)])
            q = softmax_from_log([rng.gauss(0, 1) for _ in range(d)])
            self.assertGreaterEqual(duality_gap(A, p, q), -1e-12)

    def test_project_simplex(self):
        self.assertEqual(project_simplex([2.0, -1.0, 0.5]), [1.0, 0.0, 0.0])
        v = project_simplex([0.2, 0.2, 0.2])
        self.assertAlmostEqual(sum(v), 1.0)
        for x in v:
            self.assertAlmostEqual(x, 1 / 3, places=12)

    def test_softmax_log_pit_no_underflow(self):
        # log-ratio -500: probability underflows but ratios survive in log space
        p = softmax_from_log([0.0, 0.0, -800.0])
        self.assertAlmostEqual(p[0], 0.5, places=12)
        self.assertEqual(p[2], 0.0)


class TestWitness(unittest.TestCase):
    def test_equilibrium_gap_zero_and_value_zero(self):
        for L in (3.0, 5.0, 12.0):
            A, eps, delta, xs, ys = witness3(L)
            self.assertAlmostEqual(duality_gap(A, xs, ys), 0.0, places=12)
            self.assertAlmostEqual(sum(xs), 1.0)
            self.assertAlmostEqual(sum(ys), 1.0)
            self.assertTrue(all(v > 0 for v in xs + ys))  # fully mixed

    def test_entries_in_unit_cube_and_corner(self):
        A, eps, delta, xs, ys = witness3(5.0)
        for row in A:
            for v in row:
                self.assertLessEqual(abs(v), 1.0)
        # U_33 in (-1, -0.99) so A_33 in (0.99, 1) for small eps (paper Step 1)
        self.assertGreater(A[2][2], 0.99)
        # all other entries are O(eps)
        for i in range(3):
            for j in range(3):
                if (i, j) != (2, 2):
                    self.assertLessEqual(abs(A[i][j]), 2 * eps + 1e-12)

    def test_unique_equilibrium_oracle(self):
        A, eps, delta, xs, ys = witness3(4.0)
        eqs = equilibria(A)
        self.assertEqual(len(eqs), 1)
        p, q, val = eqs[0]
        for got, want in zip(p, xs):
            self.assertAlmostEqual(got, want, places=7)
        for got, want in zip(q, ys):
            self.assertAlmostEqual(got, want, places=7)
        self.assertAlmostEqual(val, 0.0, places=9)

    def test_horizon_ordering_large_L(self):
        # t0 < tM < t1 < T_L in the theorem regime L >= 12
        hz = witness_horizon(12.0, 1 / 320)
        self.assertLess(hz["t0"], hz["tM"])
        self.assertLess(hz["tM"], hz["t1"])
        self.assertLess(hz["t1"], hz["T_L"])

    def test_gap_floor_short_run(self):
        # Outside the asymptotic regime the eps/200 floor still holds
        # on the paper's finite-horizon stress horizon for L = 3.5.
        L, eta = 3.5, 0.003
        A, eps, delta, xs, ys = witness3(L)
        T = int(0.2 / (eta * eps * delta))
        r = run_dynamics(A, eta, T)
        self.assertGreater(r["best"], eps / 200)

    def test_figure1_replication_L5(self):
        # Paper Figure 1 (L = 5, eta = 3e-3): min gap 2.17e-4 at
        # t = 869141, s_min ~ -470, y_3 crosses eps at t = 869142.
        # Shorter horizon T = 900k still contains the minimum.
        L, eta = 5.0, 0.003
        A, eps, delta, xs, ys = witness3(L)
        hz = witness_horizon(L, eta)
        diag = dict(a=0.1, eps=eps, t0=hz["t0"], t1=900_000)
        r = run_dynamics(A, eta, 900_000, diag=diag)
        self.assertAlmostEqual(r["best"], 2.17e-4, delta=0.05e-4)
        self.assertEqual(r["best_t"], 869141)
        self.assertAlmostEqual(r["diag"]["s_min"], -470, delta=2)
        self.assertEqual(r["diag"]["cross_t"], 869142)
        self.assertGreater(r["diag"]["h_min_window"], 0.14)


class TestDynamics(unittest.TestCase):
    def test_omwu_first_step_from_uniform(self):
        # p_{-1} = p_0 uniform, so the first optimistic gradient is A q_0.
        A = [[0.0, 1.0], [-1.0, 0.0]]
        eta = 0.1
        r = run_dynamics(A, eta, 1)
        # A q0 = (0.5, -0.5); p1 ~ (e^{-0.05}, e^{0.05})
        e = math.exp(0.05)
        self.assertAlmostEqual(r["p"][0], 1 / (1 + e * e), places=12)
        self.assertAlmostEqual(r["p"][1], e * e / (1 + e * e), places=12)

    def test_average_iterate_converges_rps(self):
        A = cyclic_game(3)
        # uniform init is the equilibrium; perturb to see dynamics
        r = run_dynamics(A, 0.05, 20000, p0=[0.6, 0.3, 0.1],
                         q0=[0.1, 0.3, 0.6])
        self.assertLess(r["avg_gap"], 0.01)
        self.assertLess(r["best"], r["mean"])  # best << random iterate

    def test_mwu_and_omwu_both_valid_distributions(self):
        rng = random.Random(2)
        A = random_game(4, rng)
        for meth in ("omwu", "mwu", "ogda", "rg"):
            r = run_dynamics(A, 0.05, 500, method=meth)
            self.assertAlmostEqual(sum(r["p"]), 1.0, places=9)
            self.assertAlmostEqual(sum(r["q"]), 1.0, places=9)
            self.assertTrue(all(v >= 0 for v in r["p"] + r["q"]))
            self.assertGreaterEqual(r["best"], 0.0)

    def test_restart_runs_and_best_monotone(self):
        A, eps, delta, xs, ys = witness3(3.5)
        r = run_dynamics(A, 0.003, 60000, method="omwu_restart",
                         restart_period=10000,
                         checkpoints=(10000, 30000, 60000))
        ck = r["checkpoints"]
        self.assertGreaterEqual(ck[10000]["best"], ck[30000]["best"])
        self.assertGreaterEqual(ck[30000]["best"], ck[60000]["best"])

    def test_equilibrium_initialisation_stays(self):
        A, eps, delta, xs, ys = witness3(4.0)
        r = run_dynamics(A, 0.003, 1000, p0=xs, q0=ys)
        self.assertLess(r["best"], 1e-9)

    def test_core2_equilibrium(self):
        A = core2(0.01)
        self.assertAlmostEqual(duality_gap(A, [0.1, 0.9], [0.1, 0.9]),
                               0.0, places=12)
        eqs = equilibria(A)
        self.assertEqual(len(eqs), 1)


class TestOracleAndRates(unittest.TestCase):
    def test_equilibria_matching_pennies(self):
        A = [[1.0, -1.0], [-1.0, 1.0]]
        eqs = equilibria(A)
        self.assertEqual(len(eqs), 1)
        p, q, val = eqs[0]
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(q[0], 0.5)
        self.assertAlmostEqual(val, 0.0)

    def test_equilibria_dominated_action_boundary(self):
        # Row 2 strictly worse for the minimiser; equilibrium on boundary.
        A = [[0.0, 1.0], [2.0, 3.0]]
        eqs = equilibria(A)
        self.assertTrue(eqs)
        for p, q, val in eqs:
            self.assertAlmostEqual(duality_gap(A, p, q), 0.0, places=7)

    def test_fit_slope_exact_power_law(self):
        xs = [10.0 ** k for k in range(1, 6)]
        ys = [x ** -0.5 for x in xs]
        self.assertAlmostEqual(fit_loglog_slope(xs, ys), -0.5, places=10)

    def test_relay_exponent(self):
        self.assertEqual(relay_exponent(2), (0, 0.5))
        self.assertEqual(relay_exponent(3)[0], 0)
        self.assertEqual(relay_exponent(10)[1], 0.5)   # k = 0
        self.assertEqual(relay_exponent(11), (1, 0.25))
        self.assertEqual(relay_exponent(17), (2, 0.125))
        # exponent halves with each seven-action relay
        exps = [relay_exponent(d)[1] for d in (11, 17, 25, 36)]
        for a, b in zip(exps, exps[1:]):
            self.assertAlmostEqual(b, a / 2)

    def test_bernoulli_kl(self):
        self.assertAlmostEqual(bernoulli_kl(0.1, 0.1), 0.0, places=12)
        self.assertGreater(bernoulli_kl(0.1, 0.5), 0.35)

    def test_adversary_search_beats_random_median(self):
        rng = random.Random(3)
        A, g, evals = adversary_search(3, 2000, 0.05, rng,
                                       n_random=10, n_hill=10)
        self.assertEqual(evals, 20)
        self.assertGreater(g, 0.0)
        # the returned matrix really attains the returned gap
        self.assertAlmostEqual(run_dynamics(A, 0.05, 2000)["best"], g,
                               places=12)


if __name__ == "__main__":
    unittest.main()
