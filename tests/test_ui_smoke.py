"""Executes app.py end-to-end with a fake `streamlit` (no browser) to catch NameErrors, wrong
arguments and numerical failures in the interface code. It cannot check the visual layout."""
import os
import runpy
import sys
import unittest

import matplotlib

matplotlib.use("Agg")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import fake_streamlit  # noqa: E402


def run_app(**kw):
    saved = sys.modules.get("streamlit")
    st = fake_streamlit.make(**kw)
    sys.modules["streamlit"] = st
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        for _ in range(3):
            try:
                runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
                break
            except fake_streamlit._Rerun:
                continue
    finally:
        os.chdir(old)
        if saved is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = saved
    return st


class TestAppRuns(unittest.TestCase):
    def test_default_run(self):
        st = run_app()
        self.assertNotIn("error", st.calls)
        self.assertGreater(st.calls.count("pyplot"), 10)

    def test_all_buttons_and_checkboxes(self):
        st = run_app(press=True, check=True)
        self.assertGreater(st.calls.count("pyplot"), 12)
        self.assertTrue(any(c.startswith("download:") for c in st.calls))
        self.assertIn("download:Pairwise difference graph (PNG)", st.calls)
        self.assertIn("download:Math vs impl difference chart (PNG)", st.calls)
        self.assertIn("download:Divided-difference heatmap (PNG)", st.calls)

    def test_difference_plot_edge_cases(self):
        import numpy as np
        from interpolab.viz import export, plots

        t = np.linspace(0, 1, 50)
        # All-zero pairwise difference
        f1 = plots.plot_pairwise_difference(t, np.zeros_like(t), "A", "B", nodes_x=np.array([0.0, 1.0]), query=(0.5, 0.0))
        self.assertGreater(len(export.figure_bytes(f1)), 1000)

        # Difference breakdown including exact 0.0
        f2 = plots.plot_difference_breakdown([
            {"comparison": "A vs B", "max |difference|": 0.0, "meaning": "implementation / rounding only"},
            {"comparison": "A vs C", "max |difference|": 0.25, "meaning": "genuinely different interpolants (mathematics)"},
        ], eps=2.22e-16)
        self.assertGreater(len(export.figure_bytes(f2)), 1000)

        # Divided-difference heatmap on 2x2 table
        T = np.array([[1.0, 2.0], [3.0, np.nan]])
        f3 = plots.plot_divided_differences(np.array([0.0, 1.0]), T)
        self.assertGreater(len(export.figure_bytes(f3)), 1000)

        # Held-out errors with large spread (triggers symlog)
        f4 = plots.plot_heldout_errors(np.array([0.2, 0.5, 0.8]), {"Linear": [0.01, -0.02, 0.01], "Poly": [5.0, -12.0, 8.0]})
        self.assertGreater(len(export.figure_bytes(f4)), 1000)

        # Empty spacing profile & comparison
        self.assertGreater(len(export.figure_bytes(plots.plot_spacing_profile([]))), 1000)
        self.assertGreater(len(export.figure_bytes(plots.plot_method_comparison([]))), 1000)
        self.assertGreater(len(export.figure_bytes(plots.plot_noise_amplification([]))), 1000)


if __name__ == "__main__":
    unittest.main()
