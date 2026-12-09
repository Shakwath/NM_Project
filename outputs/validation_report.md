# Validation report

Python 3.12.3, NumPy 2.5.4, Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39

**38 checks passed, 0 failed, 1 informational.**

| case | method | test | expected | actual | tolerance | result | settings |
|---|---|---|---|---|---|---|---|
| 1 Linear | Lagrange | P(0.5) = 2*0.5+1 | 2 | 2 (/diff/ = 4.44e-16) | 1e-12 | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Lagrange | max /f-P/ on [0,2], 401 pts | <= 1.000000e-12 (exact) | 1.332268e-15 | - | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Newton divided difference | P(0.5) = 2*0.5+1 | 2 | 2 (/diff/ = 0.00e+00) | 1e-12 | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Newton divided difference | max /f-P/ on [0,2], 401 pts | <= 1.000000e-12 (exact) | 8.881784e-16 | - | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Piecewise linear | P(0.5) = 2*0.5+1 | 2 | 2 (/diff/ = 0.00e+00) | 1e-12 | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Piecewise linear | max /f-P/ on [0,2], 401 pts | <= 1.000000e-12 (exact) | 8.881784e-16 | - | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Natural cubic spline | P(0.5) = 2*0.5+1 | 2 | 2 (/diff/ = 0.00e+00) | 1e-12 | PASS | nodes [0, 0.3, 2], float64 |
| 1 Linear | Natural cubic spline | max /f-P/ on [0,2], 401 pts | <= 1.000000e-12 (exact) | 8.881784e-16 | - | PASS | nodes [0, 0.3, 2], float64 |
| 2 Cubic | Lagrange | max /f-P/ (degree-3 polynomial is reproduced exactly) | <= 1.000000e-11 (exact up to rounding) | 1.332268e-15 | - | PASS | nodes [-1, 0, 0.4, 2], 401 grid pts on [-1,2], float64 |
| 2 Cubic | Newton divided difference | max /f-P/ (degree-3 polynomial is reproduced exactly) | <= 1.000000e-11 (exact up to rounding) | 8.881784e-16 | - | PASS | nodes [-1, 0, 0.4, 2], 401 grid pts on [-1,2], float64 |
| 2 Cubic | Lagrange vs Newton | max /P_L - P_N/ (same polynomial; difference = rounding) | <= 1.000000e-11 (bound) | 1.776357e-15 | - | PASS | nodes [-1, 0, 0.4, 2], 401 grid pts on [-1,2], float64 |
| 2 Cubic | Piecewise linear | NOT exact (linear: degree 1; natural spline: f''(x) != 0 at the ends) | max error > 1e-3 | 2.332e+00 | - | PASS | nodes [-1, 0, 0.4, 2], 401 grid pts on [-1,2], float64 |
| 2 Cubic | Natural cubic spline | NOT exact (linear: degree 1; natural spline: f''(x) != 0 at the ends) | max error > 1e-3 | 1.255e+00 | - | PASS | nodes [-1, 0, 0.4, 2], 401 grid pts on [-1,2], float64 |
| 3 exp(x) | Lagrange | max error vs polynomial error bound e^1.5/4! * max/prod(x-x_i)/ | <= 2.159699e-02 (theory) | 1.076497e-02 | - | PASS | nodes [0, 0.2, 0.9, 1.5], 601 grid pts on [0,1.5], float64 |
| 3 exp(x) | Newton divided difference | max error vs polynomial error bound e^1.5/4! * max/prod(x-x_i)/ | <= 2.159699e-02 (theory) | 1.076497e-02 | - | PASS | nodes [0, 0.2, 0.9, 1.5], 601 grid pts on [0,1.5], float64 |
| 3 exp(x) | Piecewise linear | max error vs h_max^2/8 * max f'' | <= 2.745035e-01 (theory) | 1.509042e-01 | - | PASS | nodes [0, 0.2, 0.9, 1.5], 601 grid pts on [0,1.5], float64 |
| 3 exp(x) | all | max errors (global vs piecewise) | recorded | Lagrange: 1.08e-02, Newton divided difference: 1.08e-02, Piecewise linear: 1.51e-01, Natural cubic spline: 7.77e-02 | - | info | nodes [0, 0.2, 0.9, 1.5], 601 grid pts on [0,1.5], float64 |
| 4 sin clustered | Lagrange | max error vs /f^(n)/<=1 bound prod/x-x_i//n! | <= 3.646242e-04 (theory) | 3.326964e-04 | - | PASS | 8 clustered nodes (cluster [0,0.25], gap [0.25,2.6], cluster [2.6,pi]), 1001 grid pts |
| 4 sin clustered | Newton divided difference | max error vs /f^(n)/<=1 bound prod/x-x_i//n! | <= 3.646242e-04 (theory) | 3.326964e-04 | - | PASS | 8 clustered nodes (cluster [0,0.25], gap [0.25,2.6], cluster [2.6,pi]), 1001 grid pts |
| 4 sin clustered | Piecewise linear | largest error lies inside the largest gap [0.25, 2.6] | x* in [0.25, 2.6] | x* = 1.458, error 6.084e-01 | - | PASS | 8 clustered nodes (cluster [0,0.25], gap [0.25,2.6], cluster [2.6,pi]), 1001 grid pts |
| 4 sin clustered | Natural cubic spline | max error in gap larger than inside clusters | gap error > cluster error | gap 8.461e-02, clusters 1.463e-03 | - | PASS | 8 clustered nodes (cluster [0,0.25], gap [0.25,2.6], cluster [2.6,pi]), 1001 grid pts |
| 5 Runge | Piecewise linear | global polynomial oscillates: max error(Lagrange) > max error(method) | 3.717e+00 > 1.020e-01 | Lagrange 3.717e+00, Piecewise linear 1.020e-01 | - | PASS | 13 irregular nodes, 2001 grid pts on [-1,1], float64 |
| 5 Runge | Natural cubic spline | global polynomial oscillates: max error(Lagrange) > max error(method) | 3.717e+00 > 1.559e-02 | Lagrange 3.717e+00, Natural cubic spline 1.559e-02 | - | PASS | 13 irregular nodes, 2001 grid pts on [-1,1], float64 |
| 5 Runge | Lagrange | variation ratio TV(P)/TV(data) exceeds that of piecewise linear (extra wiggles) | > 1.0 (linear = 1.0) | 10.050 | - | PASS | 13 irregular nodes, 2001 grid pts on [-1,1], float64 |
| 5 Runge | Lagrange | largest oscillation near the interval ends (/x/ > 0.8) | /x*/ > 0.8 | x* = -0.953 | - | PASS | 13 irregular nodes, 2001 grid pts on [-1,1], float64 |
| 6 Natural spline | Natural cubic spline | value continuity at interior knots | <= 1.000000e-09 (tolerance) | 2.220446e-16 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | slope continuity at interior knots | <= 1.000000e-09 (tolerance) | 1.110223e-16 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | curvature continuity at interior knots | <= 1.000000e-09 (tolerance) | 1.110223e-16 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | S''(x_0) = 0 (natural end condition) | <= 1.000000e-09 (tolerance) | 0.000000e+00 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | S''(x_n) = 0 (natural end condition) | <= 1.000000e-09 (tolerance) | 0.000000e+00 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | interpolation conditions S(x_i) = y_i | <= 1.000000e-09 (tolerance) | 0.000000e+00 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | second derivatives M vs independent dense solve (numpy.linalg.solve) | <= 1.000000e-10 (tolerance) | 2.220446e-16 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 6 Natural spline | Natural cubic spline | max /S - scipy CubicSpline(natural)/ on 801 pts | <= 1.000000e-10 (tolerance) | 2.220446e-16 | - | PASS | 6 nonuniform nodes [0, 0.4, 1.1, 1.3, 2.5, 4.0], float64 |
| 7 Validation | Dataset | duplicate abscissa rejected | error reported | 1 error(s) | - | PASS | Dataset validation layer |
| 7 Validation | Dataset | near-coincident nodes warned (not silently changed) | warning reported | 2 warning(s) | - | PASS | Dataset validation layer |
| 7 Validation | Dataset | insufficient data (1 point) rejected | error reported | 1 error(s) | - | PASS | Dataset validation layer |
| 7 Validation | CSV import | missing values reported and rows dropped (no imputation) | 2 missing, 3 rows kept | 2 missing, 3 rows kept | - | PASS | Dataset validation layer |
| 7 Validation | CSV import | non-finite value rejected | error reported | 1 error(s) | - | PASS | Dataset validation layer |
| 7 Validation | Dataset | unsorted input is sorted and the change logged | x = [1,2,3] + log entry | x = [1.0, 2.0, 3.0], log: sorted points by x (input was not in increasing order) | - | PASS | Dataset validation layer |

## Study summaries

### Spacing (Runge function, n = 15)
| nodes | method | max_error | rmse |
|---|---|---|---|
| uniform | Lagrange | 7.195e+00 | 1.771e+00 |
| uniform | Newton divided difference | 7.195e+00 | 1.771e+00 |
| uniform | Piecewise linear | 5.976e-02 | 1.834e-02 |
| uniform | Natural cubic spline | 2.483e-03 | 7.549e-04 |
| random | Lagrange | 8.277e+00 | 1.601e+00 |
| random | Newton divided difference | 8.277e+00 | 1.601e+00 |
| random | Piecewise linear | 5.848e-02 | 2.101e-02 |
| random | Natural cubic spline | 1.714e-02 | 3.916e-03 |
| clustered | Lagrange | 4.522e-01 | 1.397e-01 |
| clustered | Newton divided difference | 4.522e-01 | 1.397e-01 |
| clustered | Piecewise linear | 8.000e-01 | 2.795e-01 |
| clustered | Natural cubic spline | 6.715e-01 | 2.234e-01 |
| chebyshev | Lagrange | 4.660e-02 | 2.500e-02 |
| chebyshev | Newton divided difference | 4.660e-02 | 2.500e-02 |
| chebyshev | Piecewise linear | 6.733e-02 | 2.336e-02 |
| chebyshev | Natural cubic spline | 2.625e-02 | 8.594e-03 |

### Noise sensitivity (n = 15 uniform nodes, f = sin 2x)
| kind | method | sigma | mean amplification | max amplification | mean RMSE vs truth |
|---|---|---|---|---|---|
| interpolation | Lagrange | 0.001 | 104 | 235.8 | 0.0221 |
| interpolation | Newton divided difference | 0.001 | 104 | 235.8 | 0.0221 |
| interpolation | Piecewise linear | 0.001 | 1.93 | 3.062 | 0.005767 |
| interpolation | Natural cubic spline | 0.001 | 2.02 | 3.168 | 0.001329 |
| regression (approximation, not interpolation) | Least-squares polynomial (degree 5) | 0.001 | nan | nan | 0.0005047 |
| interpolation | Lagrange | 0.01 | 104 | 235.8 | 0.221 |
| interpolation | Newton divided difference | 0.01 | 104 | 235.8 | 0.221 |
| interpolation | Piecewise linear | 0.01 | 1.93 | 3.062 | 0.008992 |
| interpolation | Natural cubic spline | 0.01 | 2.02 | 3.168 | 0.008417 |
| regression (approximation, not interpolation) | Least-squares polynomial (degree 5) | 0.01 | nan | nan | 0.004144 |
| interpolation | Lagrange | 0.1 | 104 | 235.8 | 2.21 |
| interpolation | Newton divided difference | 0.1 | 104 | 235.8 | 2.21 |
| interpolation | Piecewise linear | 0.1 | 1.93 | 3.062 | 0.07128 |
| interpolation | Natural cubic spline | 0.1 | 2.02 | 3.168 | 0.08329 |
| regression (approximation, not interpolation) | Least-squares polynomial (degree 5) | 0.1 | nan | nan | 0.04122 |

### Application: sensor hold-out
| method | training nodes | held-out points | max node residual | held-out max |e| | held-out MAE | held-out RMSE |
|---|---|---|---|---|---|---|
| Lagrange | 14 | 6 | 0 | 84.53 | 14.32 | 34.51 |
| Newton divided difference | 14 | 6 | 3.454e-11 | 84.53 | 14.32 | 34.51 |
| Piecewise linear | 14 | 6 | 0 | 0.31 | 0.1478 | 0.1688 |
| Natural cubic spline | 14 | 6 | 0 | 0.4116 | 0.1398 | 0.192 |

Timing results are machine dependent; see study_timing.csv.
