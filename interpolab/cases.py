"""Test-case definitions from the specification, shared by tests, experiments and the UI presets."""
from __future__ import annotations

import math
from pathlib import Path

from .data import Dataset, compile_expression, read_csv_file

ROOT = Path(__file__).resolve().parent.parent
SENSOR_CSV = ROOT / "sample_data" / "sensor_temperature_sample.csv"

CASES = {
    "linear": dict(title="Linear: 2x + 1, nodes 0, 0.3, 2", expr="2*x+1", nodes=[0, 0.3, 2], query=0.5),
    "cubic": dict(title="Cubic: x^3 - 2x + 1, nodes -1, 0, 0.4, 2", expr="x^3-2*x+1", nodes=[-1, 0, 0.4, 2]),
    "exp": dict(title="exp(x), nodes 0, 0.2, 0.9, 1.5", expr="exp(x)", nodes=[0, 0.2, 0.9, 1.5]),
    "sin_clustered": dict(title="sin(x), clustered nodes on [0, pi]", expr="sin(x)",
                          nodes=[0, 0.05, 0.12, 0.25, 2.6, 2.9, 3.05, math.pi]),
    "runge": dict(title="Runge 1/(1+25x^2), irregular nodes in [-1, 1]", expr="1/(1+25*x^2)",
                  nodes=[-1, -0.84, -0.65, -0.49, -0.33, -0.17, 0.02, 0.17, 0.35, 0.49, 0.67, 0.83, 1.0]),
    "spline": dict(title="Natural spline on nonuniform nodes", expr="sin(x)+0.1*x^2",
                   nodes=[0, 0.4, 1.1, 1.3, 2.5, 4.0]),
}


def case_dataset(key):
    c = CASES[key]
    f = compile_expression(c["expr"])
    xs = list(map(float, c["nodes"]))
    ds = Dataset(xs, f(xs), name=c["title"], reference_expr=c["expr"])
    ds.log.append("preset from the specification's test-case table")
    return ds


def validation_demo():
    """Dataset with a duplicate and a near-coincident node (to show the validation messages)."""
    return Dataset([0, 1, 1, 2, 2.0000001, 3, 4], [0, 1, 1.2, 4, 4, 9, 16], name="Validation demo (invalid on purpose)")


def sensor_dataset():
    rows, labels, _ = read_csv_file(SENSOR_CSV)
    ds = Dataset.from_rows(rows, name="Sensor temperature (synthetic sample)",
                           x_label="hour of day", y_label="temperature (deg C)")
    ds.log.append("loaded sample_data/sensor_temperature_sample.csv (synthetic illustrative data)")
    return ds


def presets():
    """name -> zero-argument callable returning a Dataset."""
    out = {CASES[k]["title"]: (lambda k=k: case_dataset(k)) for k in CASES}
    out["Sensor temperature, irregular hours (synthetic sample)"] = sensor_dataset
    out["Validation demo: duplicate + near-coincident nodes"] = validation_demo
    return out
