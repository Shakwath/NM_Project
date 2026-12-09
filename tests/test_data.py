import unittest

import numpy as np

from interpolab.data import (Dataset, DataValidationError, ExpressionError, compile_expression,
                             dataset_from_function, import_csv, make_nodes)


class TestDataset(unittest.TestCase):
    def test_edit_add_delete_sort(self):
        d = Dataset([3, 1, 2], [9, 1, 4])
        d.add_point(0, 0)
        d.edit_point(0, 3, 10)
        d.delete_point(1)
        d.sort()
        xs, ys = d.arrays()
        self.assertEqual(list(xs), [0, 2, 3])
        self.assertEqual(list(ys), [0, 4, 10])
        self.assertTrue(any("sorted" in m for m in d.log))

    def test_duplicates_rejected(self):
        rep = Dataset([0, 1, 1, 2], [0, 1, 2, 3]).validate()
        self.assertFalse(rep.ok)
        with self.assertRaises(DataValidationError):
            Dataset([0, 1, 1, 2], [0, 1, 2, 3]).arrays()

    def test_non_finite_rejected_on_entry(self):
        d = Dataset()
        for bad in (float("nan"), float("inf"), "abc", None):
            with self.assertRaises(DataValidationError):
                d.add_point(bad, 1.0)

    def test_insufficient_data(self):
        self.assertFalse(Dataset([1.0], [1.0]).validate().ok)
        self.assertFalse(Dataset().validate().ok)

    def test_near_coincident_warning_but_no_resampling(self):
        d = Dataset([0, 1, 1.00001, 2, 3, 4], [0, 1, 1, 2, 3, 4])
        rep = d.validate()
        self.assertTrue(rep.ok)
        self.assertTrue(any("nearly coincident" in w for w in rep.warnings))
        self.assertEqual(len(d.x), 6)                         # nothing removed or resampled

    def test_spacing_table_flags_gap(self):
        rows = Dataset([0, 1, 2, 3, 10], [0, 0, 0, 0, 0]).spacing_table()
        self.assertEqual(rows[-1]["flag"], "large gap")

    def test_from_rows_handles_blank_and_missing(self):
        d = Dataset.from_rows([(0, 1), (None, None), (1, None), (float("nan"), 2), (2, 5), (3, float("inf"))])
        self.assertEqual(d.x, [0.0, 2.0])
        self.assertEqual(len(d.rejected), 1)
        self.assertFalse(d.validate().ok)
        self.assertEqual(sum("ignored" in m for m in d.log), 2)

    def test_csv_import_header_missing_and_delimiters(self):
        rows, labels, rep = import_csv("t;v\n0;1\n1;\n2;4\n")
        self.assertEqual(labels, ("t", "v"))
        self.assertEqual(rows, [(0.0, 1.0), (2.0, 4.0)])
        self.assertEqual(rep.n_missing, 1)
        rows, labels, _ = import_csv(b"\xef\xbb\xbf0,1\n1,2\n")
        self.assertEqual(rows, [(0.0, 1.0), (1.0, 2.0)])

    def test_csv_roundtrip(self):
        d = Dataset([0, 0.5, 2], [1, 2, 3], x_label="t", y_label="v")
        rows, labels, _ = import_csv(d.to_csv())
        self.assertEqual(labels, ("t", "v"))
        self.assertEqual(rows, [(0.0, 1.0), (0.5, 2.0), (2.0, 3.0)])


class TestGenerators(unittest.TestCase):
    def test_node_kinds_sorted_distinct_in_range(self):
        for kind in ("uniform", "random", "clustered", "chebyshev"):
            x = make_nodes(kind, -1, 1, 12, seed=4)
            self.assertEqual(len(x), 12)
            self.assertTrue(np.all(np.diff(x) > 0), kind)
            self.assertTrue(x[0] >= -1 and x[-1] <= 1, kind)

    def test_reproducible_with_seed(self):
        a = dataset_from_function("sin(x)", 0, 3, 9, "random", seed=5, noise_sd=0.1)
        b = dataset_from_function("sin(x)", 0, 3, 9, "random", seed=5, noise_sd=0.1)
        self.assertEqual(a.y, b.y)

    def test_undefined_points_removed_and_logged(self):
        d = dataset_from_function("log(x)", -1, 1, 11, "uniform")
        self.assertTrue(all(v > 0 for v in d.x))
        self.assertTrue(any("not finite" in m for m in d.log))


class TestSafeParser(unittest.TestCase):
    def test_valid_expressions(self):
        x = np.array([0.5, 1.0, 2.0])
        for expr, ref in (("2*x+1", 2 * x + 1), ("x^3 - 2*x + 1", x ** 3 - 2 * x + 1), ("sin(x)", np.sin(x)),
                          ("1/(1+25*x**2)", 1 / (1 + 25 * x ** 2)), ("exp(-x)*cos(pi*x)", np.exp(-x) * np.cos(np.pi * x)),
                          ("-x", -x), ("3", np.full(3, 3.0))):
            np.testing.assert_allclose(compile_expression(expr)(x), ref, rtol=1e-12, err_msg=expr)

    def test_malicious_or_unsupported_rejected(self):
        for bad in ("__import__('os').system('echo hi')", "x.__class__", "open('f')", "[x]", "lambda x: x",
                    "x if x else 1", "(1).real", "'a'", "eval('1')", "sin(x, 2)", "a+x", "", "x +",
                    "True", "x[0]", "x if", "x@x", "x//2", "x%2", "sin(x=1)", "1+" * 150 + "x"):
            with self.assertRaises(ExpressionError, msg=bad):
                compile_expression(bad)

    def test_huge_power_does_not_hang_or_crash(self):
        out = compile_expression("9**9**9**9 + x")(np.array([1.0]))
        self.assertFalse(np.isfinite(out[0]))


if __name__ == "__main__":
    unittest.main()
