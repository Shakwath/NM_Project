import unittest

from interpolab.analysis import experiments as ex


class TestSpecificationCases(unittest.TestCase):
    def test_all_seven_cases_pass(self):
        rows = ex.run_validation_cases()
        cases = {r["case"][0] for r in rows}
        self.assertEqual(cases, set("1234567"))
        failed = [r for r in rows if r["result"] == "FAIL"]
        self.assertEqual(failed, [], "\n".join(f"{r['case']} {r['method']}: {r['test']} -> {r['actual']}" for r in failed))
        for r in rows:                                 # every row documents expected/actual/tolerance/settings
            for k in ("expected", "actual", "tolerance", "settings"):
                self.assertTrue(str(r[k]).strip())

    def test_application_holdout(self):
        rows, (x, y, keep, held) = ex.application_holdout(every=3)
        by = {r["method"]: r for r in rows}
        self.assertGreater(len(held), 0)
        # low-order piecewise methods predict held-out temperatures; the degree-13 polynomial does not
        self.assertLess(by["Piecewise linear"]["held-out max |e|"], 1.0)
        self.assertGreater(by["Lagrange"]["held-out max |e|"], 10 * by["Piecewise linear"]["held-out max |e|"])


if __name__ == "__main__":
    unittest.main()
