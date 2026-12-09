import unittest

import numpy as np

from interpolab.algorithms import (CORE_METHODS, METHODS, InterpolationError, LagrangeInterpolant,
                                   NaturalCubicSpline, NewtonInterpolant, PchipInterpolant,
                                   PiecewiseLinearInterpolant, build, divided_difference_table,
                                   solve_tridiagonal)

X = np.array([0.0, 0.4, 1.1, 1.3, 2.5, 4.0])
Y = np.sin(X) + 0.1 * X ** 2
T = np.linspace(0, 4, 97)


class TestNodeReproduction(unittest.TestCase):
    def test_all_methods_reproduce_nodes(self):
        for m in METHODS:
            it = build(m, X, Y)
            self.assertLess(np.max(np.abs(it(X) - Y)), 1e-10, m)

    def test_local_degree_reproduces_nodes(self):
        for d in (1, 2, 3, 4):
            for cls in (LagrangeInterpolant, NewtonInterpolant):
                self.assertLess(np.max(np.abs(cls(X, Y, degree=d)(X) - Y)), 1e-10, (cls.__name__, d))


class TestPolynomials(unittest.TestCase):
    def test_lagrange_equals_newton(self):
        self.assertLess(np.max(np.abs(LagrangeInterpolant(X, Y)(T) - NewtonInterpolant(X, Y)(T))), 1e-11)

    def test_barycentric_equals_textbook_form(self):
        L = LagrangeInterpolant(X, Y)
        self.assertLess(np.max(np.abs(L(T) - L.evaluate_direct(T))), 1e-11)

    def test_matches_numpy_polyfit(self):
        ref = np.polyval(np.polyfit(X, Y, len(X) - 1), T)
        self.assertLess(np.max(np.abs(NewtonInterpolant(X, Y)(T) - ref)), 1e-8)

    def test_exact_for_polynomial_of_degree_below_n(self):
        x = np.array([-1.0, 0.0, 0.4, 2.0])
        f = lambda t: t ** 3 - 2 * t + 1
        t = np.linspace(-1, 2, 50)
        for cls in (LagrangeInterpolant, NewtonInterpolant):
            self.assertLess(np.max(np.abs(cls(x, f(x))(t) - f(t))), 1e-12)

    def test_divided_difference_values(self):
        x, y = np.array([0.0, 1.0, 3.0]), np.array([1.0, 3.0, 2.0])
        T3 = divided_difference_table(x, y)
        self.assertAlmostEqual(T3[0, 1], 2.0)
        self.assertAlmostEqual(T3[1, 1], -0.5)
        self.assertAlmostEqual(T3[0, 2], -5 / 6)

    def test_worked_example_value(self):
        x, y = np.array([0.0, 1.0, 3.0]), np.array([1.0, 3.0, 2.0])
        self.assertAlmostEqual(LagrangeInterpolant(x, y)(2.0), 10 / 3)
        self.assertAlmostEqual(NewtonInterpolant(x, y)(2.0), 10 / 3)

    def test_local_stencil_contains_query_interval(self):
        L = LagrangeInterpolant(X, Y, degree=3)
        for q in (0.1, 1.2, 3.9):
            s, idx = L.stencil(q)
            i = int(np.searchsorted(X, q, side="right") - 1)
            i = min(max(i, 0), len(X) - 2)
            self.assertTrue(idx[0] <= i and i + 1 <= idx[-1])

    def test_steps_sum_to_value(self):
        N = NewtonInterpolant(X, Y)
        st = N.steps(1.7)
        self.assertAlmostEqual(st["value"], N(1.7), places=10)
        L = LagrangeInterpolant(X, Y)
        self.assertAlmostEqual(L.contributions(1.7)["value"], L(1.7), places=10)
        self.assertAlmostEqual(float(np.sum(L.contributions(1.7)["L"])), 1.0, places=10)  # partition of unity


class TestPiecewiseLinear(unittest.TestCase):
    def test_matches_numpy_interp(self):
        self.assertLess(np.max(np.abs(PiecewiseLinearInterpolant(X, Y)(T) - np.interp(T, X, Y))), 1e-12)


class TestSpline(unittest.TestCase):
    def test_tridiagonal_solver_against_dense(self):
        rng = np.random.default_rng(0)
        n = 12
        lo, up = rng.uniform(0.1, 1, n - 1), rng.uniform(0.1, 1, n - 1)
        dg, rhs = rng.uniform(3, 4, n), rng.normal(size=n)
        A = np.diag(dg) + np.diag(lo, -1) + np.diag(up, 1)
        self.assertLess(np.max(np.abs(solve_tridiagonal(lo, dg, up, rhs) - np.linalg.solve(A, rhs))), 1e-12)

    def test_continuity_and_natural_conditions(self):
        v = NaturalCubicSpline(X, Y).verify(1e-10)
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["S''(x_0)"], 0.0)

    def test_numerical_derivative_continuity(self):
        sp = NaturalCubicSpline(X, Y)
        eps = 1e-7
        for xk in X[1:-1]:
            for order in (0, 1, 2):
                f = lambda t: sp.derivative(t, order)[0] if order else sp(t)
                self.assertAlmostEqual(f(xk - eps), f(xk + eps), delta=1e-5)

    def test_reproduces_linear_function_exactly(self):
        x = np.array([0, 0.3, 2.0])
        self.assertAlmostEqual(NaturalCubicSpline(x, 2 * x + 1)(0.5), 2.0, places=12)

    def test_two_nodes_is_a_line(self):
        sp = NaturalCubicSpline([0, 2], [1, 5])
        self.assertAlmostEqual(sp(1.0), 3.0)

    def test_extrapolation_is_linear_and_flagged(self):
        sp = NaturalCubicSpline(X, Y)
        self.assertTrue(np.isnan(sp(5.0)))                       # default: no extrapolation
        v1, v2, v3 = sp(np.array([5.0, 6.0, 7.0]), extrapolate=True)
        self.assertAlmostEqual(v3 - v2, v2 - v1, places=10)      # linear continuation
        self.assertTrue(sp.is_extrapolation(5.0))

    def test_against_scipy(self):
        try:
            from scipy.interpolate import CubicSpline
        except ImportError:
            self.skipTest("scipy not installed")
        self.assertLess(np.max(np.abs(NaturalCubicSpline(X, Y)(T) - CubicSpline(X, Y, bc_type="natural")(T))), 1e-12)


class TestPchip(unittest.TestCase):
    def test_monotone_data_gives_monotone_curve(self):
        x, y = np.array([0, 1, 2, 3, 4.0]), np.array([0, 0.1, 0.2, 5.0, 5.1])
        t = np.linspace(0, 4, 400)
        self.assertTrue(np.all(np.diff(PchipInterpolator(x, y)(t)) >= -1e-12))

    def test_against_scipy(self):
        try:
            from scipy.interpolate import PchipInterpolator as Ref
        except ImportError:
            self.skipTest("scipy not installed")
        self.assertLess(np.max(np.abs(PchipInterpolant(X, Y)(T) - Ref(X, Y)(T))), 1e-12)


def PchipInterpolator(x, y):
    return PchipInterpolant(x, y)


class TestRobustness(unittest.TestCase):
    def test_invalid_nodes_rejected(self):
        for x, y in (([0, 1, 1], [0, 1, 2]), ([2, 1, 0], [0, 1, 2]), ([0], [1]),
                     ([0, np.nan, 2], [0, 1, 2]), ([0, 1], [np.inf, 1]), ([0, 1, 2], [1, 2])):
            for m in CORE_METHODS:
                with self.assertRaises(InterpolationError, msg=(m, x, y)):
                    build(m, x, y)

    def test_extrapolation_nan_by_default(self):
        for m in METHODS:
            it = build(m, X, Y)
            self.assertTrue(np.isnan(it(-1.0)), m)
            self.assertFalse(np.isnan(it(-1.0, extrapolate=True)), m)

    def test_scalar_in_scalar_out_and_shapes(self):
        it = build("Lagrange", X, Y)
        self.assertIsInstance(it(1.0), float)
        self.assertEqual(it(np.zeros((2, 3)) + 1.0).shape, (2, 3))

    def test_float32_precision_runs_and_is_less_accurate(self):
        t = np.linspace(0, 4, 50)
        e32 = np.max(np.abs(np.asarray(build("Natural cubic spline", X, Y, dtype=np.float32)(t), float) - np.asarray(build("Natural cubic spline", X, Y)(t))))
        self.assertGreater(e32, 0)
        self.assertLess(e32, 1e-4)

    def test_distinct_nodes_merged_by_float32_are_rejected(self):
        with self.assertRaises(InterpolationError):
            build("Lagrange", [1.0, 1.0 + 1e-10, 2.0], [0, 1, 2], dtype=np.float32)


if __name__ == "__main__":
    unittest.main()
