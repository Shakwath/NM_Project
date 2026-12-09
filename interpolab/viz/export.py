"""Export helpers: CSV tables, readable equation text, figure images (PNG / PDF)."""
from __future__ import annotations

import csv
import io


def figure_bytes(fig, fmt="png", dpi=150):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def rows_to_csv(rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        return ""
    fieldnames = fieldnames or list(rows[0].keys())
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def columns_to_csv(columns):
    """dict name -> sequence (equal lengths) -> CSV text."""
    names = list(columns)
    n = len(next(iter(columns.values()))) if names else 0
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(names)
    for i in range(n):
        w.writerow([repr(float(columns[k][i])) for k in names])
    return out.getvalue()


def equations_text(interpolants, header=""):
    parts = [header] if header else []
    for name, it in interpolants.items():
        parts.append(f"=== {name} ===\n{it.equation_text()}")
    return "\n\n".join(parts) + "\n"
