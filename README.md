# InterpoLab - Interactive Interpolation Visualizer for Unequally Spaced Data
CSE 4746 Numerical Methods Lab, Project 2B

InterpoLab builds, plots, compares and analyses interpolants for irregularly spaced (x, y) data:
**Lagrange**, **Newton divided difference**, **piecewise linear** and **natural cubic spline**
(plus optional **PCHIP**). All algorithms are written from scratch (NumPy is used only for arrays;
SciPy only to cross-check results in tests).

## 1. How to run

### Requirements
Python 3.9 or newer (developed with 3.12). Check with `python --version`.

### Install (once)
```bash
cd interpolab                      # the project folder (contains app.py)

# create an isolated environment (recommended)
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Windows (cmd):          .venv\Scripts\activate.bat
# macOS / Linux:          source .venv/bin/activate

pip install -r requirements.txt
```

### Start the interactive application
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. Stop with `Ctrl+C` in the terminal.
If `streamlit` is not found, use `python -m streamlit run app.py`.

### Run the tests (59 tests, about 3 seconds)
```bash
python -m unittest discover -s tests -v
```

### Reproduce all experiments, tables and plots
```bash
python run_experiments.py            # writes CSV, PNG and validation_report.md into ./outputs
python run_experiments.py --out my_results
```
The folder `outputs/` already contains the results of one run (timings depend on the machine).

## 2. Using the application

| Tab | What you do |
|---|---|
| **1 Data** | Choose a source: table editor (add/edit/delete rows), CSV upload, generate from a function (safe parser, e.g. `sin(x)+0.5*x^2`, uniform/random/clustered/Chebyshev nodes, optional seeded noise), or a preset (the specification's test cases, the sensor sample, a deliberately invalid dataset). The validation messages, spacing table and preprocessing log are shown under the table. |
| **Sidebar** | Precision (float32/float64), methods, node subset, global polynomial or local degree, query x, curve resolution, extrapolation switch (off by default, regions are labelled), zoom window and y-range. |
| **2 Interpolate** | Overlay plot with active segment/stencil highlighted, query results, and per-method intermediate quantities: divided-difference table, Newton term-by-term slider, Lagrange basis values and contributions, segment formulas, spline knots and coefficients with continuity verification. |
| **3 Errors** | Node residuals (reproduction) versus predictive error against an analytical function or held-out observations (MAE, RMSE, max error, relative error only where the reference is not near zero); signed and absolute error plots; timing of construction and evaluation with node count, degree, precision and query count. |
| **4 Compare** | One table for all methods on identical data/grid/precision/reference: accuracy, smoothness class, oscillation, cost, node-selection effect, noise sensitivity, and "mathematics vs implementation" differences. |
| **5 Inverse** | Solve P(x) = y\* by successive approximation x_(k+1) = g(x_k) with tolerance, iteration cap, residual check, non-convergence detection and a note about other branches. |
| **6 Learn** | Formulas, a worked example, applicability/limitations, interactive Runge demo and a noise demo (interpolation vs least-squares regression). |
| **7 Application** | Reconstruction of missing sensor readings with held-out validation, units, assumptions and limitations. |
| **8 Export** | CSV tables, equations as text, plots as PNG (PDF optional). |

**CSV format:** two columns (x, y), header optional; comma, semicolon or tab separated. Blank/NaN cells are
reported and the row is dropped (never imputed); `inf` is rejected; duplicate x values make the dataset invalid.

## 3. Project layout
```
app.py                        Streamlit interface (thin: no numerical code)
run_experiments.py            reproducible experiments -> outputs/
interpolab/
  algorithms/                 lagrange.py newton.py linear.py cubic_spline.py pchip.py inverse.py base.py
  data/                       dataset.py (validation, CSV) parser.py (safe expressions) generators.py
  analysis/                   errors.py timing.py shape.py experiments.py
  viz/                        plots.py export.py
  cases.py  education.py      test-case definitions; teaching text
tests/                        unit tests, specification test cases, UI smoke test
sample_data/                  sensor_temperature_sample.csv (SYNTHETIC illustrative data)
outputs/                      results of run_experiments.py
```

## 4. Design decisions (justification)
* **Python + NumPy + Matplotlib + Streamlit.** Readable numerical code, fast to iterate, runs on any OS. Matplotlib
  figures are plain objects, so exactly the same code produces the on-screen plots, the exported images and the
  experiment plots; zoom is provided with window sliders.
* **Barycentric Lagrange evaluation** (weights scaled by the interval capacity) for stability; the textbook sum
  `y_i L_i(x)` is also implemented and used for the step-by-step view and for cross-checking.
* **Newton form** is evaluated in nested (Horner-like) form from the divided-difference table.
* **Natural cubic spline:** the tridiagonal system for the second derivatives is solved with the Thomas algorithm
  (diagonally dominant, so stable without pivoting). Continuity of value, slope and curvature, and S'' = 0 at the ends,
  are verified numerically. Outside the node range the natural spline continues linearly (S'' = 0 there).
* **Local degree** for Lagrange/Newton uses the `degree+1` nodes around the query interval; this gives the
  "node subset and degree" control and the highlighted stencil. Local stencils are piecewise, so not globally C0 between stencils.
* **No silent changes to data:** missing rows are dropped *and logged*, duplicates and non-finite values make the
  dataset invalid, near-coincident nodes only warn, nothing is resampled.
* **Safe function input:** expressions are parsed with `ast` and a whitelist; `eval`/`exec` are never used.
* **Errors:** e_j = f(t_j) - P(t_j). Predictive error uses an independent grid (cell centres, never on a node) or
  held-out observations; node residuals are reported separately and labelled as not measuring accuracy.
* **Timing** measures construction and evaluation separately (median of repeated runs; plotting and I/O excluded).

## 5. Requirement checklist
| Spec section | Where |
|---|---|
| 2.1 data input/management | `interpolab/data/`, tab 1 |
| 2.2 / 2.3 algorithms and formulas | `interpolab/algorithms/` |
| 2.3 successive approximation | `algorithms/inverse.py`, tab 5 |
| 2.4 visualization and parameter control | `viz/plots.py`, tabs 2 and sidebar |
| 2.5 error and performance analysis | `analysis/errors.py`, `timing.py`, tab 3 |
| 2.6 comparative analysis | `analysis/shape.py`, tab 4, `run_experiments.py` |
| 2.7 reporting and export | `viz/export.py`, tab 8 |
| 2.8 educational support and application | `education.py`, tabs 6 and 7 |
| 4 testing and validation | `tests/`, `analysis/experiments.py::run_validation_cases`, `outputs/validation_report.md` |
| 5 optional | PCHIP, Chebyshev nodes, barycentric scaling, least-squares regression demo |

## 6. Known limitations
* The sensor file is **synthetic** (a diurnal curve plus noise) so that the application demo runs out of the box.
  Replace it with real logger data for your report and state the real units and conditions.
* The Streamlit interface was exercised with a simulated Streamlit (no browser) and all numerical code is covered by
  tests, but the visual layout was not inspected in a real browser by the author. If a widget misbehaves with your
  Streamlit version, `pip install "streamlit>=1.35"` and report the message.
* Global high-degree polynomial interpolation is numerically fragile by nature (Runge phenomenon, float32 breakdown);
  the application warns above degree 15 instead of hiding it.
