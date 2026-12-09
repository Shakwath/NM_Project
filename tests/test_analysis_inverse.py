import unittest

import numpy as np

from interpolab.algorithms import NaturalCubicSpline, build, successive_approximation
from interpolab.analysis import node_residuals, noise_sensitivity, reference_errors, shape_metrics, time_method


class TestMetrics(unittest.TestCase):
    def test_formulas(self):
        t = np.array([0.0, 1, 2, 3])
        f = np.array([1.0, 2, 3, 4])
        p = np.array([1.0, 1, 5, 4])                 # e = [0, 1, -2, 0]
        m = reference_errors(t, f, p)
        self.assertAlmostEqual(m["max |e|"], 2.0)
        self.assertAlmostEqual(m["MAE"], 3 / 4)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(5 / 4))
        self.assertAlmostEqual(m["mean e (bias)"], -1 / 4)
        self.assertEqual(m["max |e| at x"], 2.0)

    def test_signed_error_definition_is_reference_minus_prediction(self):
        self.assertAlmostEqual(reference_errors([0], [3.0], [2.0])["mean e (bias)"], 1.0)

    def test_relative_error_only_for_nonzero_reference(self):
        m = reference_errors([0, 1, 2], [0.0, 1e-9, 10.0], [0.5, 0.5, 9.0])
        self.assertEqual(m["points for relative error"], 1)
        self.assertAlmostEqual(m["max relative error"], 0.1)

    def test_nan_predictions_excluded_and_counted(self):
        m = reference_errors([0, 1, 2], [1, 2, 3], [1, np.nan, 3])
        self.assertEqual((m["points used (m)"], m["points excluded"]), (2, 1))

    def test_no_valid_points(self):
        self.assertTrue(np.isnan(reference_errors([0], [1], [np.nan])["RMSE"]))

    def test_node_residual_small_but_not_predictive(self):
        x = np.linspace(-1, 1, 13)
        y = 1 / (1 + 25 * x ** 2)
        it = build("Lagrange", x, y)
        _, rmax = node_residuals(it, x, y)
        t = np.linspace(-1, 1, 401)
        pred_err = reference_errors(t, 1 / (1 + 25 * t ** 2), it(t))["max |e|"]
        self.assertLess(rmax, 1e-12)
        self.assertGreater(pred_err, 0.5)             # tiny node residual says nothing about accuracy


class TestShapeAndNoise(unittest.TestCase):
    def test_variation_ratio_of_linear_is_one(self):
        x = np.linspace(0, 1, 6)
        y = np.array([0, 1, 0.5, 2, 1, 3.0])
        t = np.linspace(0, 1, 501)
        self.assertAlmostEqual(shape_metrics(t, build("Piecewise linear", x, y)(t), y)["variation ratio TV(P)/TV(data)"], 1.0, places=2)

    def test_noise_amplification_linear_vs_lagrange(self):
        x = np.linspace(-1, 1, 15)
        y = np.sin(2 * x)
        t = np.linspace(-1, 1, 301)
        lin = noise_sensitivity("Piecewise linear", x, y, t, 0.01, 10)["mean amplification"]
        lag = noise_sensitivity("Lagrange", x, y, t, 0.01, 10)["mean amplification"]
        self.assertLess(lin, 4)
        self.assertGreater(lag, 10 * lin)

    def test_timing_record_fields(self):
        x = np.linspace(0, 1, 20)
        r = time_method("Natural cubic spline", x, np.sin(x), np.linspace(0, 1, 100), repeats=2)
        for k in ("n_nodes", "degree", "precision", "n_queries", "construct_ms", "evaluate_ms"):
            self.assertIn(k, r)
        self.assertEqual((r["n_nodes"], r["n_queries"], r["precision"]), (20, 100, "float64"))
        self.assertGreater(r["construct_ms"], 0)


class TestInverse(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 3, 7)
        self.sp = NaturalCubicSpline(self.x, self.x ** 2 + 1)

    def test_converges_to_root(self):
        r = successive_approximation(self.sp, 5.0, (1.0, 3.0), tol=1e-12, domain=(0, 3))
        self.assertTrue(r.converged, r.message)
        self.assertAlmostEqual(float(self.sp(r.x)), 5.0, places=10)
        self.assertLessEqual(r.residual, 1e-12)
        self.assertGreater(len(r.history), 1)

    def test_not_bracketed_reports_failure(self):
        r = successive_approximation(self.sp, 100.0, (0.0, 3.0))
        self.assertFalse(r.converged)
        self.assertIn("not bracketed", r.message)

    def test_iteration_cap_reported(self):
        r = successive_approximation(self.sp, 5.0, (1.0, 3.0), tol=1e-30, max_iter=3)
        self.assertFalse(r.converged)
        self.assertIn("not converged", r.message)

    def test_other_branches_and_non_monotone_warning(self):
        x = np.linspace(0, 2 * np.pi, 13)
        sp = NaturalCubicSpline(x, np.sin(x))
        r = successive_approximation(sp, 0.5, (0.0, 1.5), domain=(0, 2 * np.pi))
        self.assertTrue(r.converged)
        self.assertGreaterEqual(len(r.other_branches), 1)         # sin x = 0.5 has a second solution
        r2 = successive_approximation(sp, 0.5, (0.0, 3.0), domain=(0, 2 * np.pi))
        self.assertTrue(any("not monotone" in w for w in r2.warnings))

    def test_newton_scheme_converges_where_chord_struggles(self):
        x = np.linspace(0, 2 * np.pi, 13)
        sp = NaturalCubicSpline(x, np.sin(x))
        r = successive_approximation(sp, 0.99, (0.0, 1.5707), tol=1e-12, scheme="newton")
        self.assertTrue(r.converged, r.message)
        self.assertAlmostEqual(float(sp(r.x)), 0.99, places=10)

    def test_invalid_branch(self):
        self.assertFalse(successive_approximation(self.sp, 5.0, (3.0, 1.0)).converged)


if __name__ == "__main__":
    unittest.main()
