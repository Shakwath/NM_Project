"""Dataset container: manual editing, CSV import, validation and spacing diagnostics."""
from __future__ import annotations

import csv
import io
import math
import os
from dataclasses import dataclass, field

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}


class DataValidationError(ValueError):
    """Raised when a dataset cannot be used for interpolation."""


@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors


def is_missing(v):
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() in MISSING_TOKENS
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return False


class Dataset:
    """Ordered list of (x, y) pairs plus metadata and a preprocessing log.

    Points may be added/edited/deleted freely (even duplicates, so the user can see and fix
    them); `validate()` reports problems and `arrays()` refuses to return invalid data."""

    NEAR_COINCIDENT_REL = 1e-3     # spacing < 0.1 % of the mean spacing -> warning
    IDENTICAL_REL = 1e-12          # spacing < 1e-12 of the range -> indistinguishable -> error
    UNEVEN_RATIO = 1e3             # max/min spacing ratio that triggers a conditioning warning

    def __init__(self, x=(), y=(), name="dataset", x_label="x", y_label="y", reference_expr=None):
        self.x, self.y = [], []
        self.name, self.x_label, self.y_label, self.reference_expr = name, x_label, y_label, reference_expr
        self.log, self.rejected = [], []
        for xi, yi in zip(x, y):
            self.add_point(xi, yi, log=False)

    # ------------------------------------------------------------- editing
    @staticmethod
    def _num(v, what):
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise DataValidationError(f"{what} is not a number: {v!r}") from None
        if not math.isfinite(f):
            raise DataValidationError(f"{what} must be finite (got {f})")
        return f

    def add_point(self, x, y, log=True):
        xf, yf = self._num(x, "x"), self._num(y, "y")
        self.x.append(xf)
        self.y.append(yf)
        if log:
            self.log.append(f"added point ({xf:g}, {yf:g})")

    def edit_point(self, index, x, y):
        xf, yf = self._num(x, "x"), self._num(y, "y")
        self.x[index], self.y[index] = xf, yf
        self.log.append(f"edited point #{index} to ({xf:g}, {yf:g})")

    def delete_point(self, index):
        xv, yv = self.x.pop(index), self.y.pop(index)
        self.log.append(f"deleted point ({xv:g}, {yv:g})")

    def sort(self):
        order = sorted(range(len(self.x)), key=lambda i: self.x[i])
        if order != list(range(len(self.x))):
            self.x, self.y = [self.x[i] for i in order], [self.y[i] for i in order]
            self.log.append("sorted points by x (input was not in increasing order)")

    def copy(self):
        d = Dataset(self.x, self.y, self.name, self.x_label, self.y_label, self.reference_expr)
        d.log, d.rejected = list(self.log), list(self.rejected)
        return d

    @classmethod
    def from_rows(cls, rows, **meta):
        """Build from (x, y) rows that may contain blanks (table editor, CSV).

        Fully blank rows are ignored; rows with one missing value are dropped and reported
        (never imputed); non-finite values are rejected and make the dataset invalid."""
        ds = cls(**meta)
        for k, (xv, yv) in enumerate(rows, start=1):
            mx, my = is_missing(xv), is_missing(yv)
            if mx and my:
                continue
            if mx or my:
                ds.log.append(f"row {k}: missing {'x' if mx else 'y'} value, row ignored (not imputed)")
                continue
            try:
                xf, yf = float(xv), float(yv)
            except (TypeError, ValueError):
                ds.log.append(f"row {k}: non-numeric entry, row ignored")
                continue
            if not (math.isfinite(xf) and math.isfinite(yf)):
                ds.rejected.append(f"row {k}: non-finite value (x={xv}, y={yv}) rejected")
                continue
            ds.x.append(xf)
            ds.y.append(yf)
        return ds

    # ---------------------------------------------------------- validation
    def sorted_pairs(self):
        order = sorted(range(len(self.x)), key=lambda i: self.x[i])
        return [self.x[i] for i in order], [self.y[i] for i in order]

    def validate(self, min_points=2):
        rep = ValidationReport()
        rep.errors.extend(self.rejected)
        xs, _ = self.sorted_pairs()
        n = len(xs)
        if n < min_points:
            rep.errors.append(f"insufficient data: {n} valid point(s), at least {min_points} required")
            return rep
        span = xs[-1] - xs[0]
        h = [b - a for a, b in zip(xs, xs[1:])]
        mean_h = span / (n - 1) if n > 1 else 0
        for i, hi in enumerate(h):
            if hi == 0 or (span > 0 and hi < self.IDENTICAL_REL * span):
                rep.errors.append(f"duplicate abscissa x = {xs[i]:g} (spacing {hi:.3g}); "
                                  "interpolation needs distinct nodes")
            elif hi < self.NEAR_COINCIDENT_REL * mean_h:
                rep.warnings.append(f"nearly coincident nodes x = {xs[i]:g} and {xs[i + 1]:g} "
                                    f"(spacing {hi:.3g} is {hi / mean_h:.2e} of the mean): "
                                    "expect ill-conditioning")
        positive = [hi for hi in h if hi > 0]
        if positive and max(positive) / min(positive) > self.UNEVEN_RATIO:
            rep.warnings.append(f"very uneven spacing (largest/smallest = {max(positive) / min(positive):.3g}); "
                                "global high-degree polynomials may be unstable")
        if self.log and any("ignored" in m for m in self.log):
            rep.warnings.append("some rows were ignored because of missing/non-numeric values (see log)")
        if n == 2:
            rep.warnings.append("only 2 points: every method reduces to a straight line")
        return rep

    def require_valid(self):
        rep = self.validate()
        if not rep.ok:
            raise DataValidationError("; ".join(rep.errors))
        return rep

    def arrays(self):
        """Sorted (x, y) as NumPy arrays; raises DataValidationError if the data are invalid."""
        import numpy as np
        self.require_valid()
        xs, ys = self.sorted_pairs()
        return np.array(xs), np.array(ys)

    def spacing_table(self):
        xs, _ = self.sorted_pairs()
        h = [b - a for a, b in zip(xs, xs[1:])]
        mean_h = sum(h) / len(h) if h else 0
        med_h = sorted(h)[len(h) // 2] if h else 0
        rows = []
        for i, hi in enumerate(h):
            flag = ""
            if hi == 0:
                flag = "DUPLICATE"
            elif mean_h and hi < self.NEAR_COINCIDENT_REL * mean_h:
                flag = "near-coincident"
            elif med_h and hi > 3 * med_h:
                flag = "large gap"
            rows.append({"interval": i, "x_i": xs[i], "x_i+1": xs[i + 1], "spacing h": hi,
                         "h / mean h": (hi / mean_h if mean_h else float("nan")), "flag": flag})
        return rows

    def to_csv(self):
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow([self.x_label, self.y_label])
        for xv, yv in zip(*self.sorted_pairs()):
            w.writerow([repr(xv), repr(yv)])
        return out.getvalue()


# ------------------------------------------------------------------ CSV import
@dataclass
class ImportReport:
    n_data_rows: int = 0
    n_missing: int = 0
    n_nonnumeric: int = 0
    n_nonfinite: int = 0
    messages: list = field(default_factory=list)


def import_csv(source, x_col=0, y_col=1):
    """Parse CSV text/bytes. Returns (rows, (x_label, y_label), ImportReport).

    Rows with missing or non-numeric entries are dropped and reported; non-finite values
    (inf) are kept in `rows` so that validation rejects the dataset visibly."""
    if isinstance(source, bytes):
        source = source.decode("utf-8-sig", errors="replace")
    text = source.lstrip("\ufeff")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    raw = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    rep, labels = ImportReport(), ("x", "y")
    if not raw:
        rep.messages.append("file is empty")
        return [], labels, rep

    def numeric(tok):
        try:
            float(tok)
            return True
        except ValueError:
            return False

    first = raw[0]
    if len(first) > max(x_col, y_col) and not (
            (numeric(first[x_col]) or is_missing(first[x_col])) and (numeric(first[y_col]) or is_missing(first[y_col]))):
        labels = (first[x_col].strip() or "x", first[y_col].strip() or "y")
        raw = raw[1:]
        rep.messages.append(f"header detected: columns '{labels[0]}', '{labels[1]}'")
    rows = []
    for k, r in enumerate(raw, start=1):
        rep.n_data_rows += 1
        if len(r) <= max(x_col, y_col):
            rep.n_nonnumeric += 1
            rep.messages.append(f"data row {k}: too few columns, ignored")
            continue
        xt, yt = r[x_col].strip(), r[y_col].strip()
        if is_missing(xt) or is_missing(yt):
            rep.n_missing += 1
            rep.messages.append(f"data row {k}: missing value ({xt or '<blank>'}, {yt or '<blank>'}), "
                                "row dropped (not imputed)")
            continue
        try:
            xv, yv = float(xt), float(yt)
        except ValueError:
            rep.n_nonnumeric += 1
            rep.messages.append(f"data row {k}: non-numeric entry ({xt}, {yt}), row ignored")
            continue
        if not (math.isfinite(xv) and math.isfinite(yv)):
            rep.n_nonfinite += 1
            rep.messages.append(f"data row {k}: non-finite value ({xt}, {yt}) will be rejected by validation")
        rows.append((xv, yv))
    return rows, labels, rep


def read_csv_file(path, **kw):
    with open(os.fspath(path), "rb") as fh:
        return import_csv(fh.read(), **kw)
