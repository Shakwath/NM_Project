"""InterpoLab - interactive interpolation visualizer for unequally spaced data.

Run with:   streamlit run app.py
All numerical algorithms live in the `interpolab` package; this file only wires the interface."""
import html

import numpy as np
import pandas as pd
import streamlit as st

from interpolab import education
from interpolab.algorithms import (CORE_METHODS, METHODS, POLYNOMIAL_METHODS, InterpolationError, build,
                                   find_interval, successive_approximation)
from interpolab.analysis import experiments as ex
from interpolab.analysis import (node_residuals, noise_sensitivity, polynomial_regression, reference_errors,
                                 shape_metrics, time_method)
from interpolab.cases import case_dataset, presets
from interpolab.data import (NODE_KINDS, Dataset, ExpressionError, compile_expression, dataset_from_function,
                             import_csv, make_nodes)
from interpolab.viz import export, plots

st.set_page_config(page_title="InterpoLab", page_icon="📐", layout="wide", initial_sidebar_state="expanded")
S = st.session_state
OUT = {}                                   # artefacts collected for the Export tab


# ============================================================================== styling helpers
CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
}
.il-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0e7490 100%);
    color: #f8fafc;
    padding: 1.25rem 1.55rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}
.il-hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
}
.il-hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.15;
}
.il-hero-sub {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin: 0.35rem 0 0.75rem 0;
}
.il-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.il-chip {
    display: inline-block;
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #f1f5f9;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
}
.il-section-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2563eb;
    margin-bottom: 0.15rem;
}
.il-card {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 11px;
    padding: 0.85rem 1rem;
    background: rgba(148, 163, 184, 0.06);
    margin-bottom: 0.75rem;
}
.il-card-title {
    font-weight: 650;
    font-size: 0.92rem;
    margin-bottom: 0.25rem;
}
.il-sb-brand {
    padding: 0.35rem 0 0.5rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    margin-bottom: 0.75rem;
}
.il-sb-title {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}
.il-sb-sub {
    font-size: 0.78rem;
    opacity: 0.72;
}
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.35rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.28);
    padding-bottom: 0.25rem;
}
[data-testid="stTabs"] button[role="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 0.45rem 0.85rem;
    font-weight: 500;
}
[data-testid="stMetric"] {
    border-radius: 11px;
}
[data-testid="stExpander"] {
    border-radius: 11px;
}
</style>
"""


def section_header(tag, title, caption=None):
    st.markdown(f'<div class="il-section-tag">{html.escape(tag)}</div>', unsafe_allow_html=True)
    st.subheader(title)
    if caption:
        st.caption(caption)


def fmt_num(v, fmt=".4g"):
    if v is None or not np.isfinite(v):
        return "n/a"
    return format(float(v), fmt)


# ============================================================================ state helpers
def load_dataset(ds, messages=()):
    xs, ys = ds.sorted_pairs()
    S.table = pd.DataFrame({"x": xs, "y": ys})
    S.meta = dict(name=ds.name, x_label=ds.x_label, y_label=ds.y_label, reference_expr=ds.reference_expr)
    S.log = list(messages) + list(ds.log)
    S.rejected = list(ds.rejected)
    S.ver = S.get("ver", 0) + 1


if "table" not in S:
    load_dataset(case_dataset("exp"))


# ======================================================================================== header
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
_ds_name = S.meta.get("name", "dataset")
_n_rows = len(S.table)
_prec_badge = S.get("prec", "float64")
_meth_count = len(S.get("methods", CORE_METHODS))
st.markdown(
    f"""
    <div class="il-hero">
      <div class="il-hero-top">
        <div class="il-hero-title">InterpoLab</div>
        <div class="il-chips">
          <span class="il-chip">CSE 4746 · Project 2B</span>
          <span class="il-chip">Dataset: {html.escape(str(_ds_name))}</span>
          <span class="il-chip">{_n_rows} rows</span>
          <span class="il-chip">{html.escape(str(_prec_badge))}</span>
          <span class="il-chip">{_meth_count} methods</span>
        </div>
      </div>
      <div class="il-hero-sub">
        Interactive interpolation visualizer, difference analyzer, and error benchmark for unequally spaced data.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "1 · Data",
    "2 · Interpolate",
    "3 · Errors",
    "4 · Compare",
    "5 · Inverse",
    "6 · Learn",
    "7 · Application",
    "8 · Export",
])


# --------------------------------------------------------------------------------- 1 Data tab
with tabs[0]:
    section_header("Input & Diagnostics", "Dataset management",
                   "Enter points manually, upload CSV, generate from an analytical expression, or load a preset.")
    src = st.radio(
        "Source",
        ["Table editor (manual entry)", "CSV upload", "Generate from a function", "Preset (test cases / sample data)"],
        horizontal=True,
    )
    if src == "CSV upload":
        up = st.file_uploader("CSV with two columns (x, y); header optional; comma, semicolon or tab separated",
                              type=["csv", "txt"])
        if up is not None and S.get("last_upload") != (up.name, up.size):
            rows, labels, rep = import_csv(up.getvalue())
            ds0 = Dataset.from_rows(rows, name=up.name, x_label=labels[0], y_label=labels[1])
            S.last_upload = (up.name, up.size)
            load_dataset(ds0, [f"CSV import of {up.name}: {rep.n_data_rows} data rows"] + rep.messages)
    elif src == "Generate from a function":
        c1, c2 = st.columns([2, 1])
        expr = c1.text_input("f(x) =", value="sin(x)",
                             help="Safe parser: numbers, x, pi, e, + - * / ^, sin cos tan exp log sqrt abs ...")
        kind = c2.selectbox("Node placement", NODE_KINDS)
        c3, c4, c5, c6, c7 = st.columns(5)
        a = c3.number_input("a", value=0.0)
        b = c4.number_input("b", value=3.14159)
        n = c5.number_input("number of nodes", min_value=2, max_value=500, value=10, step=1)
        noise = c6.number_input("noise sd", min_value=0.0, value=0.0, format="%.4g")
        seed = c7.number_input("random seed", min_value=0, value=0, step=1)
        if st.button("Generate dataset"):
            try:
                load_dataset(dataset_from_function(expr, float(a), float(b), int(n), kind, int(seed), float(noise)))
            except (ExpressionError, ValueError) as exc:
                st.error(f"Cannot generate: {exc}")
    elif src.startswith("Preset"):
        P = presets()
        c1, c2 = st.columns([3, 1])
        name = c1.selectbox("Preset", list(P))
        c2.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if c2.button("Load preset"):
            load_dataset(P[name]())

    st.divider()
    col_tbl, col_diag = st.columns([1.0, 1.35])
    with col_tbl:
        st.markdown("**Editable nodes** — add rows at the bottom, select rows and press Delete to remove. "
                    "Blank cells are reported, never imputed.")
        edited = st.data_editor(S.table, num_rows="dynamic", key=f"editor{S.ver}")

    ds = Dataset.from_rows(list(edited[["x", "y"]].itertuples(index=False, name=None)), **S.meta)
    ds.rejected = list(S.rejected) + ds.rejected
    ds.sort()
    ds.log = list(S.log) + ds.log
    report = ds.validate()
    spacing_rows = ds.spacing_table()

    with col_diag:
        st.markdown("**Dataset diagnostics & spacing profile**")
        hs = [r["spacing h"] for r in spacing_rows if r["spacing h"] > 0]
        k1, k2, k3 = st.columns(3)
        k1.metric("Valid nodes", f"{len(ds.x)}", border=True)
        if len(ds.x) >= 2:
            k2.metric("Domain", f"[{min(ds.x):.4g}, {max(ds.x):.4g}]", border=True)
            ratio = (max(hs) / min(hs)) if hs else float("nan")
            k3.metric("Max / min h", fmt_num(ratio, ".3g") + "x" if np.isfinite(ratio) else "0", border=True)
        else:
            k2.metric("Domain", "n/a", border=True)
            k3.metric("Max / min h", "n/a", border=True)

        fig_sp = plots.plot_spacing_profile(spacing_rows)
        st.pyplot(fig_sp)
        OUT["fig_spacing"] = fig_sp

    for msg in report.errors:
        st.error(msg)
    for msg in report.warnings:
        st.warning(msg)
    if report.ok:
        st.success(f"Dataset valid: {len(ds.x)} distinct nodes on [{min(ds.x):.6g}, {max(ds.x):.6g}].")

    with st.expander("Adjacent spacing table (h_i = x_(i+1) - x_i)", expanded=False):
        st.dataframe(spacing_rows, hide_index=True)
    with st.expander("Preprocessing log (everything that was done to the data)"):
        for m in ds.log or ["(no preprocessing)"]:
            st.write("- " + m)
    VALID = report.ok


# ----------------------------------------------------------------------------- sidebar controls
def sidebar_controls(ds):
    sb = st.sidebar
    sb.markdown(
        '<div class="il-sb-brand">'
        '<div class="il-sb-title">InterpoLab Controls</div>'
        '<div class="il-sb-sub">Shared across Interpolate, Errors, Compare & Inverse</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    xs, ys = ds.arrays()
    n = len(xs)
    key = f"{S.ver}_{n}"

    sb.markdown("**Methods & precision**")
    precision = sb.selectbox("Floating-point precision", ["float64", "float32"], key="prec")
    methods = sb.multiselect("Methods", list(METHODS), default=list(CORE_METHODS), key="methods")
    labels = {i: f"{i}: x={xs[i]:g}" for i in range(n)}
    chosen = sb.multiselect("Nodes used (subset)", list(range(n)), default=list(range(n)),
                            format_func=lambda i: labels[i], key="nodes" + key)
    degree = None
    if len(chosen) >= 3 and not sb.checkbox("Global polynomial (all selected nodes)", True, key="glob"):
        top = len(chosen) - 1
        degree = sb.slider("Local polynomial degree (Lagrange / Newton)", 1, top, min(3, top), key="deg" + key)

    sb.divider()
    sb.markdown("**Query & evaluation**")
    lo, hi = float(xs.min()), float(xs.max())
    q = sb.number_input("Query location x", value=float(0.5 * (lo + hi)), format="%.6g", key="q" + key)
    res = sb.slider("Curve resolution (points)", 100, 5000, 600, step=100)
    extrap = sb.checkbox("Allow extrapolation (labelled, off by default)", False)
    margin = sb.slider("Extension beyond node range (% of span)", 5, 100, 25) if extrap else 0

    sb.divider()
    sb.markdown("**Plot viewport**")
    zoom = sb.slider("Zoom: visible x-window (fraction of plotted range)", 0.0, 1.0, (0.0, 1.0))
    ymanual = not sb.checkbox("Automatic y range", True)
    ylim = None
    if ymanual:
        ylim = (sb.number_input("y min", value=float(ys.min())), sb.number_input("y max", value=float(ys.max()) + 1e-3))
    return dict(xs=xs, ys=ys, n=n, precision=precision, dtype=np.float32 if precision == "float32" else np.float64,
                methods=methods, chosen=chosen, degree=degree, q=float(q), res=int(res), extrap=extrap,
                margin=margin / 100.0, zoom=zoom, ylim=ylim)


def build_all(cfg, idx=None, degree="cfg"):
    idx = cfg["chosen"] if idx is None else idx
    deg = cfg["degree"] if degree == "cfg" else degree
    its, errs = {}, {}
    for m in cfg["methods"]:
        try:
            its[m] = build(m, cfg["xs"][idx], cfg["ys"][idx], degree=deg, dtype=cfg["dtype"])
        except InterpolationError as exc:
            errs[m] = str(exc)
    return its, errs


def plot_grid(cfg, its):
    lo = min(i.domain[0] for i in its.values())
    hi = max(i.domain[1] for i in its.values())
    pad = (hi - lo) * cfg["margin"]
    return np.linspace(lo - pad, hi + pad, cfg["res"])


def main_figure(cfg, its, ds, show_reference=True):
    chosen = cfg["chosen"]
    t = plot_grid(cfg, its)
    curves = {m: (t, it(t, extrapolate=cfg["extrap"])) for m, it in its.items()}
    q = cfg["q"]
    qvals = {m: it(q, extrapolate=cfg["extrap"]) for m, it in its.items()}
    xn, yn = cfg["xs"][chosen], cfg["ys"][chosen]
    rest = np.setdiff1d(np.arange(cfg["n"]), chosen)
    ref = None
    if show_reference and ds.reference_expr:
        try:
            ref = (t, compile_expression(ds.reference_expr)(t))
        except ExpressionError:
            ref = None
    spans, ring = [], None
    if lo_hi_ok(xn, q):
        i = int(find_interval(xn, np.array([q]))[0])
        spans.append((xn[i], xn[i + 1], f"active segment [{xn[i]:.4g}, {xn[i + 1]:.4g}]"))
    for it in its.values():
        if hasattr(it, "stencil") and it.local:
            _, idx = it.stencil(q)
            ring = (it.x[idx], it.y[idx])
            break
    span = t[-1] - t[0]
    xlim = (t[0] + cfg["zoom"][0] * span, t[0] + cfg["zoom"][1] * span)
    if xlim[1] - xlim[0] <= 0 or tuple(cfg["zoom"]) == (0.0, 1.0):
        xlim = None                                  # full range: let matplotlib add its margins
    fig = plots.plot_interpolants(xn, yn, curves, unused=(cfg["xs"][rest], cfg["ys"][rest]), query=(q, qvals),
                                  spans=spans, stencil=ring, domain=(xn.min(), xn.max()) if cfg["extrap"] else None,
                                  reference=ref, xlim=xlim, ylim=cfg["ylim"], title=ds.name,
                                  xlabel=ds.x_label, ylabel=ds.y_label)
    return fig, curves, qvals


def monotone_branch(it, q, n=1201):
    """Maximal interval around q on which the interpolant is monotone (sampled)."""
    g = np.linspace(it.domain[0], it.domain[1], n)
    d = np.diff(np.asarray(it(g), dtype=np.float64))
    k = min(max(int(np.searchsorted(g, q, side="right")) - 1, 0), len(d) - 1)
    sgn = np.sign(d[k]) or 1.0
    lo = hi = k
    while lo > 0 and d[lo - 1] * sgn >= 0:
        lo -= 1
    while hi < len(d) - 1 and d[hi + 1] * sgn >= 0:
        hi += 1
    return float(g[lo]), float(g[hi + 1])


def lo_hi_ok(xn, q):
    return len(xn) >= 2 and xn[0] <= q <= xn[-1]


def show_table(rows):
    st.dataframe(rows, hide_index=True)


def need_valid(label):
    st.info(f"{label}: fix the dataset errors in the Data tab first (or select at least 2 nodes).")


CFG = None
if VALID:
    CFG = sidebar_controls(ds)
    if len(CFG["chosen"]) < 2:
        st.sidebar.error("Select at least 2 nodes.")
        CFG = None
else:
    st.sidebar.info("Controls appear once the dataset is valid.")
ITS, ERRS = ({}, {})
if CFG:
    ITS, ERRS = build_all(CFG)
    for m, msg in ERRS.items():
        st.sidebar.error(f"{m}: {msg}")
    if not ITS:
        CFG = None


# ------------------------------------------------------------------------------ 2 Interpolate tab
with tabs[1]:
    if not CFG:
        need_valid("Interpolation")
    else:
        section_header("Visualization", "Interpolating curves & query evaluation",
                       "Active segment/stencil is highlighted in amber; star markers show P(query) for each method.")
        deg_info = [it.degree_used for it in ITS.values() if it.name in POLYNOMIAL_METHODS]
        if deg_info and max(deg_info) > 15:
            st.warning(f"A global polynomial of degree {max(deg_info)} is requested: expect Runge oscillation and "
                       "rounding problems. Try fewer nodes, a local degree, or a spline.")

        xn_sel = CFG["xs"][CFG["chosen"]]
        outside_any = not lo_hi_ok(xn_sel, CFG["q"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Query x", f"{CFG['q']:.6g}", border=True)
        m2.metric("Query region", ("Extrapolation" if CFG["extrap"] else "Out of range") if outside_any else "Interpolation",
                  border=True)
        m3.metric("Selected nodes", f"{len(CFG['chosen'])} / {CFG['n']}", border=True)
        poly_label = f"deg {max(deg_info)}" if deg_info else "piecewise"
        m4.metric("Precision / Poly", f"{CFG['precision']} · {poly_label}", border=True)

        fig, curves, qvals = main_figure(CFG, ITS, ds)
        OUT["fig"], OUT["curves"] = fig, curves
        st.pyplot(fig)

        rows = []
        for m, it in ITS.items():
            outside = bool(it.is_extrapolation(CFG["q"]))
            v = qvals[m]
            rows.append({"method": m, "P(query)": v, "region": ("EXTRAPOLATION" if outside and CFG["extrap"] else
                         "outside node range - not evaluated" if outside else "interpolation"),
                         "degree": it.degree_used, "continuity": it.continuity, "precision": CFG["precision"]})
        OUT["query_rows"] = rows
        st.markdown(f"**Query results at x = {CFG['q']:g}**")
        show_table(rows)

        st.divider()
        section_header("Step-by-Step Inspection", "Intermediate calculations & difference visuals",
                       "Expand any method to inspect its algebraic representation, divided-difference heatmap, "
                       "term-contribution chart, basis functions, or spline knot continuity.")
        q = CFG["q"]
        for m, it in ITS.items():
            with st.expander(f"{m} — representation, tables & visuals"):
                st.code(it.equation_text())
                if m == "Newton divided difference":
                    T = it.table
                    st.markdown("**Divided-difference heatmap**  `f[x_i, ..., x_(i+k)]`  "
                                "(top highlighted row = Newton coefficients `c_k`)")
                    fig_dd = plots.plot_divided_differences(it.x, T)
                    st.pyplot(fig_dd)
                    OUT["fig_newton_dd"] = fig_dd

                    st.markdown("**Divided-difference table**  `f[x_i, ..., x_(i+k)]`  (row i, column k)")
                    show_table([{"x_i": f"{it.x[i]:.6g}", "y_i = f[x_i]": f"{it.y[i]:.6g}",
                                 **{f"k={k}": ("" if np.isnan(T[i, k]) else f"{T[i, k]:.6g}") for k in range(1, it.n)}}
                                for i in range(it.n)])
                    OUT["newton_table"] = [dict(zip(["x_i"] + [f"k={k}" for k in range(it.n)], [float(it.x[i])] + [float(v) for v in T[i]]))
                                           for i in range(it.n)]
                    if lo_hi_ok(it.x, q) or CFG["extrap"]:
                        st_ = it.steps(q)
                        st.markdown(f"**Nested evaluation at x = {q:g}:** `term k = c_k * prod_(j<k)(x - x_j)`")
                        c_tbl, c_bar = st.columns([1.05, 1.25])
                        with c_tbl:
                            show_table([{"k": int(k), "c_k": float(c), "prod (x-x_j)": float(p), "term": float(tm),
                                         "partial sum": float(cs)} for k, c, p, tm, cs in
                                        zip(st_["k"], st_["coef"], st_["product"], st_["term"], st_["cumulative"])])
                        with c_bar:
                            f_terms = plots.plot_term_contributions(
                                [f"k={int(k)}" for k in st_["k"]],
                                st_["term"],
                                cumulative=st_["cumulative"],
                                title=f"Newton term buildup at x = {q:g}",
                                ylabel="term / partial sum",
                                figsize=(7.2, 3.6),
                            )
                            st.pyplot(f_terms)
                        if it.m > 1:
                            k = st.slider("Show the Newton series truncated after term k", 0, it.m - 1, it.m - 1, key="nk" + m)
                            t = np.linspace(it.x[0], it.x[-1], 400)
                            f2 = plots.plot_interpolants(it.x, it.y, {f"partial sum, terms 0..{k}": (t, it.partial_evaluate(t, k))},
                                                         title="Newton series built term by term", figsize=(8.4, 3.6))
                            st.pyplot(f2)
                elif m == "Lagrange":
                    if lo_hi_ok(it.x, q) or CFG["extrap"]:
                        c = it.contributions(q)
                        st.markdown(f"**Basis values and weighted contributions at x = {q:g}** "
                                    "(their sum is P(x); the L_i sum to 1)")
                        c_tbl, c_bar = st.columns([1.05, 1.25])
                        with c_tbl:
                            show_table([{"i": int(i), "x_i": float(a), "y_i": float(b), "L_i(x)": float(L), "y_i L_i(x)": float(tm),
                                         "running sum": float(cs)} for i, a, b, L, tm, cs in
                                        zip(c["index"], c["x"], c["y"], c["L"], c["term"], c["cumulative"])])
                        with c_bar:
                            f_lc = plots.plot_term_contributions(
                                [f"i={int(i)}" for i in c["index"]],
                                c["term"],
                                cumulative=c["cumulative"],
                                title=f"Lagrange weighted terms y_i L_i({q:g})",
                                ylabel="y_i L_i(x) / running sum",
                                figsize=(7.2, 3.6),
                            )
                            st.pyplot(f_lc)
                        i_loc = st.selectbox("Plot basis polynomial L_i", list(range(it.m)), key="lb" + m)
                        s0, _ = it.stencil(q)
                        t = np.linspace(it.x[s0], it.x[s0 + it.m - 1], 300)
                        f2 = plots.plot_interpolants(it.x[s0:s0 + it.m], np.where(np.arange(it.m) == i_loc, 1.0, 0.0),
                                                     {f"L_{int(s0 + i_loc)}(x)": (t, it.basis_curve(i_loc, t, s0))},
                                                     title="Lagrange basis polynomial (1 at its own node, 0 at the others)",
                                                     figsize=(8.4, 3.6))
                        st.pyplot(f2)
                elif m == "Piecewise linear":
                    show_table(it.segments())
                    if lo_hi_ok(it.x, q):
                        i = int(it.segment_index(np.array([q]))[0])
                        st.info(f"x = {q:g} lies in segment {i}: P = {it.y[i]:g} + ({it.y[i + 1]:g} - {it.y[i]:g})"
                                f"({q:g} - {it.x[i]:g})/({it.x[i + 1]:g} - {it.x[i]:g}) = {it(q):.8g}")
                elif m == "Natural cubic spline":
                    st.markdown("**Knots and segment coefficients**")
                    kt = it.knots_table()
                    show_table(kt)
                    OUT["spline_table"] = kt
                    v = it.verify()
                    st.markdown("**Continuity verification at interior knots** (should be ~1e-15)")
                    show_table([v])
                    (st.success if v["ok"] else st.error)("C2 continuity, natural end conditions and interpolation conditions "
                                                          + ("verified." if v["ok"] else "FAILED."))
                else:
                    show_table([{"i": i, "x_i": float(xv), "y_i": float(yv), "Hermite slope d_i": float(sv)}
                                for i, (xv, yv, sv) in enumerate(zip(it.x, it.y, it.d))])


# ------------------------------------------------------------------------------------- 3 Errors tab
with tabs[2]:
    if not CFG:
        need_valid("Error analysis")
    else:
        section_header("Accuracy & Performance", "Error analysis",
                       "Node residuals show only that the curve passes through the data it was built from. "
                       "Predictive error requires an independent analytical reference or held-out observations.")
        its0 = ITS
        mode = st.radio("Reference values for predictive accuracy",
                        ["Analytical function f(x)", "Held-out observations", "None"], horizontal=True,
                        index=0 if ds.reference_expr else 1)
        xn, yn = CFG["xs"][CFG["chosen"]], CFG["ys"][CFG["chosen"]]
        its_e, t_ref, f_ref, held_pts = its0, None, None, None
        if mode.startswith("Analytical"):
            c1, c2 = st.columns([2, 1])
            expr = c1.text_input("Reference f(x)", value=ds.reference_expr or "sin(x)", key="refexpr")
            m_pts = c2.slider("Independent evaluation grid (points)", 50, 3000, 500, step=50)
            try:
                f_fun = compile_expression(expr)
                lo, hi = max(i.domain[0] for i in its0.values()), min(i.domain[1] for i in its0.values())
                t_ref = lo + (hi - lo) * (np.arange(m_pts) + 0.5) / m_pts      # cell centres: never on a node
                f_ref = f_fun(t_ref)
            except ExpressionError as exc:
                st.error(f"Reference expression: {exc}")
        elif mode.startswith("Held-out"):
            if len(xn) < 5:
                st.warning("Need at least 5 nodes to hold some out.")
            else:
                k = st.slider("Hold out every k-th interior observation", 2, max(2, min(10, len(xn) - 2)), 3)
                loc = np.arange(1, len(xn) - 1)
                held = loc[loc % k == 0]
                keep = np.setdiff1d(np.arange(len(xn)), held)
                cfg2 = dict(CFG)
                cfg2["xs"], cfg2["ys"] = xn, yn
                its_e, errs2 = build_all(cfg2, idx=keep)
                t_ref, f_ref, held_pts = xn[held], yn[held], (xn[held], yn[held])
                st.info(f"Training nodes: {len(keep)} · Held-out observations: {len(held)} "
                        f"(x = {np.round(xn[held], 4).tolist()})")
        else:
            st.info("Predictive error unavailable: no analytical function or held-out observations selected.")

        res_rows, met_rows, err_curves = [], [], {}
        for m, it in its_e.items():
            r, rmax = node_residuals(it, it.x, it.y)
            res_rows.append({"method": m, "max |node residual|": rmax})
            if t_ref is not None and f_ref is not None:
                pred = np.asarray(it(t_ref), dtype=np.float64)
                met = reference_errors(t_ref, f_ref, pred)
                met_rows.append({"method": m, **met, "precision": CFG["precision"]})
                err_curves[m] = f_ref - pred

        if met_rows:
            valid_rmses = [r for r in met_rows if np.isfinite(r.get("RMSE", np.nan))]
            best_r = min(valid_rmses, key=lambda r: r["RMSE"]) if valid_rmses else None
            max_nr = max((r["max |node residual|"] for r in res_rows if np.isfinite(r["max |node residual|"])), default=np.nan)
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Lowest RMSE method", best_r["method"] if best_r else "n/a", border=True)
            e2.metric("Best RMSE", fmt_num(best_r["RMSE"], ".3e") if best_r else "n/a", border=True)
            e3.metric("Best max |e|", fmt_num(best_r["max |e|"], ".3e") if best_r else "n/a", border=True)
            e4.metric("Max node residual", fmt_num(max_nr, ".2e"), border=True)

            st.markdown("**Predictive error at independent reference values**  `e_j = f(t_j) - P(t_j)`")
            show_table(met_rows)
            OUT["metrics"] = met_rows
            if held_pts is None:
                fig_e = plots.plot_errors(t_ref, err_curves, nodes_x=xn, xlabel=ds.x_label)
                st.pyplot(fig_e)
                OUT["fig_err"] = fig_e
            else:
                fig_ho = plots.plot_heldout_errors(held_pts[0], err_curves, xlabel=f"held-out {ds.x_label}")
                st.pyplot(fig_ho)
                OUT["fig_err"] = fig_ho
                show_table([{"x": float(a), "observed": float(b), **{m: float(b - err_curves[m][i]) for m in err_curves}}
                            for i, (a, b) in enumerate(zip(*held_pts))])

        st.divider()
        c_nr, c_perf = st.columns(2)
        with c_nr:
            st.markdown("**Node residuals** `r_i = y_i - P(x_i)` (reproduction of supplied data)")
            show_table(res_rows)
        with c_perf:
            st.markdown("**Performance** (median of 5 runs; plotting and file I/O excluded)")
            if st.checkbox("Measure construction and evaluation time"):
                tt = np.linspace(xn[0], xn[-1], CFG["res"])
                show_table([time_method(m, xn, yn, tt, degree=CFG["degree"], dtype=CFG["dtype"]) for m in its0])


# ----------------------------------------------------------------------------------- 4 Compare tab
with tabs[3]:
    if not CFG:
        need_valid("Comparison")
    else:
        section_header("Cross-Method Benchmark", "Method comparison & difference analysis",
                       "All methods below use the exact same nodes, evaluation grid, precision, and reference values.")
        xn, yn = CFG["xs"][CFG["chosen"]], CFG["ys"][CFG["chosen"]]
        lo, hi = xn.min(), xn.max()
        tg = lo + (hi - lo) * (np.arange(600) + 0.5) / 600
        f_ref = None
        if ds.reference_expr:
            try:
                f_ref = compile_expression(ds.reference_expr)(tg)
            except ExpressionError:
                pass
        if f_ref is None:
            st.info("No analytical reference for this dataset: predictive columns are unavailable (use Held-out in the Errors tab).")

        rows = []
        for m, it in ITS.items():
            p = np.asarray(it(tg), dtype=np.float64)
            sm = shape_metrics(tg, p, yn)
            tm = time_method(m, xn, yn, tg, degree=CFG["degree"], dtype=CFG["dtype"], repeats=3)
            row = {"method": m, "degree": it.degree_used, "smoothness": it.continuity,
                   "max |node residual|": node_residuals(it, xn, yn)[1]}
            if f_ref is not None:
                met = reference_errors(tg, f_ref, p)
                row.update({"max |e|": met["max |e|"], "RMSE": met["RMSE"]})
            row.update({k: v for k, v in sm.items()})
            row.update({"construct ms": tm["construct_ms"], "evaluate ms": tm["evaluate_ms"]})
            rows.append(row)

        # KPI overview cards
        c1, c2, c3, c4 = st.columns(4)
        if f_ref is not None:
            best_acc = min((r for r in rows if np.isfinite(r.get("RMSE", np.nan))), key=lambda r: r["RMSE"], default=None)
            c1.metric("Most accurate (RMSE)", best_acc["method"] if best_acc else "n/a",
                      delta=fmt_num(best_acc["RMSE"], ".2e") if best_acc else None, border=True)
        else:
            c1.metric("Methods compared", f"{len(rows)}", border=True)
        calmest = min(rows, key=lambda r: abs(r.get("variation ratio", 1.0) - 1.0)) if rows else None
        c2.metric("Lowest oscillation", calmest["method"] if calmest else "n/a",
                  delta=f"var {fmt_num(calmest.get('variation ratio'), '.3g')}" if calmest else None, border=True)
        fastest = min(rows, key=lambda r: r["construct ms"] + r["evaluate ms"]) if rows else None
        c3.metric("Fastest total time", fastest["method"] if fastest else "n/a",
                  delta=f"{fastest['construct ms'] + fastest['evaluate ms']:.2f} ms" if fastest else None, border=True)
        c4.metric("Precision", CFG["precision"], border=True)

        fig_cmp = plots.plot_method_comparison(rows)
        st.pyplot(fig_cmp)
        OUT["fig_compare"] = fig_cmp
        show_table(rows)
        OUT["compare"] = rows

        # ----------------------------------------------------- Pairwise pointwise difference graph
        st.divider()
        section_header("Difference Graph", "Pointwise difference between two methods  D(x) = P_A(x) - P_B(x)",
                       "Diverging area plot: blue shading shows where Method A exceeds Method B, rose shows where "
                       "Method B exceeds Method A. Diamonds along y = 0 mark shared interpolation nodes.")
        method_names = list(ITS.keys())
        if len(method_names) >= 2:
            d1, d2 = st.columns(2)
            def_b = 1
            if "Lagrange" in method_names and "Natural cubic spline" in method_names:
                def_a = method_names.index("Lagrange")
                def_b = method_names.index("Natural cubic spline")
            else:
                def_a, def_b = 0, 1
            m_a = d1.selectbox("Method A (minuend)", method_names, index=def_a, key="diff_ma")
            m_b = d2.selectbox("Method B (subtrahend)", method_names, index=def_b, key="diff_mb")

            pa = np.asarray(ITS[m_a](tg), dtype=np.float64)
            pb = np.asarray(ITS[m_b](tg), dtype=np.float64)
            diff_ab = pa - pb
            finite_d = diff_ab[np.isfinite(diff_ab)]
            dq = None
            if lo_hi_ok(xn, CFG["q"]) or CFG["extrap"]:
                qa = ITS[m_a](CFG["q"], extrapolate=CFG["extrap"])
                qb = ITS[m_b](CFG["q"], extrapolate=CFG["extrap"])
                if np.isfinite(qa) and np.isfinite(qb):
                    dq = float(qa - qb)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("max |P_A - P_B|", fmt_num(float(np.max(np.abs(finite_d))) if finite_d.size else np.nan, ".3e"), border=True)
            k2.metric("mean |P_A - P_B|", fmt_num(float(np.mean(np.abs(finite_d))) if finite_d.size else np.nan, ".3e"), border=True)
            k3.metric("RMS difference", fmt_num(float(np.sqrt(np.mean(finite_d ** 2))) if finite_d.size else np.nan, ".3e"), border=True)
            k4.metric(f"D({CFG['q']:g})", fmt_num(dq, ".3e"), border=True)

            fig_diff = plots.plot_pairwise_difference(
                tg, diff_ab, m_a, m_b,
                nodes_x=xn,
                query=(CFG["q"], dq) if dq is not None else None,
                xlabel=ds.x_label,
            )
            st.pyplot(fig_diff)
            OUT["fig_diff"] = fig_diff
        else:
            st.info("Select at least 2 methods in the sidebar to plot their pointwise difference D(x) = P_A(x) - P_B(x).")

        # -------------------------------------- Mathematical difference vs implementation difference
        st.divider()
        section_header("Diagnostics", "Mathematical difference or implementation difference?",
                       "Log-scale breakdown separating rounding/implementation discrepancies near machine epsilon "
                       "from genuinely different mathematical interpolants.")
        cmp_rows, L, N = [], ITS.get("Lagrange"), ITS.get("Newton divided difference")
        if L is not None and N is not None and L.degree_used == N.degree_used:
            cmp_rows.append({"comparison": "Lagrange vs Newton (same polynomial)",
                             "max |difference|": float(np.max(np.abs(L(tg) - N(tg)))), "meaning": "implementation / rounding only"})
        if L is not None:
            cmp_rows.append({"comparison": "Lagrange barycentric vs textbook sum",
                             "max |difference|": float(np.max(np.abs(L(tg[:80]) - L.evaluate_direct(tg[:80])))),
                             "meaning": "implementation / rounding only"})
        sp = ITS.get("Natural cubic spline")
        if sp is not None:
            try:
                from scipy.interpolate import CubicSpline
                cmp_rows.append({"comparison": "own spline vs scipy CubicSpline",
                                 "max |difference|": float(np.max(np.abs(sp(tg) - CubicSpline(xn.astype(float), yn.astype(float), bc_type='natural')(tg)))),
                                 "meaning": "implementation check (independent reference)"})
            except ImportError:
                pass
        if L is not None and ITS.get("Piecewise linear") is not None:
            cmp_rows.append({"comparison": "Lagrange vs piecewise linear",
                             "max |difference|": float(np.nanmax(np.abs(L(tg) - ITS["Piecewise linear"](tg)))),
                             "meaning": "genuinely different interpolants (mathematics)"})
        if L is not None and sp is not None:
            cmp_rows.append({"comparison": "Lagrange vs natural cubic spline",
                             "max |difference|": float(np.nanmax(np.abs(L(tg) - sp(tg)))),
                             "meaning": "genuinely different interpolants (mathematics)"})

        eps_val = float(np.finfo(CFG["dtype"]).eps)
        fig_brk = plots.plot_difference_breakdown(cmp_rows, eps=eps_val)
        st.pyplot(fig_brk)
        OUT["fig_diff_breakdown"] = fig_brk
        show_table(cmp_rows)

        if len(CFG["chosen"]) < CFG["n"] and f_ref is not None:
            st.markdown("**Effect of node selection** (all nodes vs the chosen subset, same reference grid)")
            cfg_all = dict(CFG)
            its_all, _ = build_all(cfg_all, idx=list(range(CFG["n"])))
            ns_rows = []
            for m in ITS:
                if m in its_all:
                    lo2, hi2 = its_all[m].domain
                    inside = (tg >= lo2) & (tg <= hi2)
                    ns_rows.append({"method": m, "max |e| subset": reference_errors(tg[inside], f_ref[inside], ITS[m](tg[inside]))["max |e|"],
                                    "max |e| all nodes": reference_errors(tg[inside], f_ref[inside], its_all[m](tg[inside]))["max |e|"]})
            show_table(ns_rows)

        st.divider()
        section_header("Stability", "Sensitivity to noise",
                       "Amplification = max|P_noisy - P_clean| / sd. Interpolants reproduce noisy data exactly, "
                       "so global polynomials can strongly amplify small measurement errors.")
        c1, c2, c3 = st.columns(3)
        sig = c1.number_input("noise sd added to y", min_value=1e-12, value=float(0.01 * max(1e-9, np.ptp(yn))), format="%.3g")
        trials = c2.slider("trials", 5, 100, 20)
        seed = c3.number_input("seed", min_value=0, value=1, step=1)
        if st.checkbox("Run noise experiment"):
            nz_rows = [noise_sensitivity(m, xn, yn, tg, float(sig), int(trials), int(seed), degree=CFG["degree"], truth=f_ref)
                       for m in ITS]
            st.pyplot(plots.plot_noise_amplification(nz_rows))
            show_table(nz_rows)


# ------------------------------------------------------------------------------------- 5 Inverse tab
with tabs[4]:
    if not CFG:
        need_valid("Inverse interpolation")
    else:
        section_header("Root Finding", "Inverse interpolation: solve P(x) = y*",
                       "Default branch is the maximal monotone run of P around query x (so the root is bracketed and unique). "
                       "Widen [a, b] to explore other branches; non-monotone branches are automatically flagged.")
        m_inv = st.selectbox("Interpolant", list(ITS), key="inv_m")
        it = ITS[m_inv]
        d0, d1 = it.domain
        qi = min(max(CFG["q"], d0), d1)
        b_lo, b_hi = monotone_branch(it, qi)
        yq, ya, yb = float(it(qi)), float(it(b_lo)), float(it(b_hi))
        if not (min(ya, yb) <= yq <= max(ya, yb)):
            yq = 0.5 * (ya + yb)
        kk = f"{S.ver}_{it.n}_{m_inv}_{qi:.6g}"
        c1, c2, c3 = st.columns(3)
        y_star = c1.number_input("target y*", value=yq, format="%.6g", key="ys" + kk)
        a_b = c2.number_input("branch a", value=float(b_lo), format="%.6g", key="a" + kk)
        b_b = c3.number_input("branch b", value=float(b_hi), format="%.6g", key="b" + kk)
        c4, c5, c6 = st.columns(3)
        tol = c4.number_input("tolerance", value=1e-10, format="%.1e", min_value=1e-16)
        max_iter = c5.slider("iteration cap", 5, 500, 100)
        custom = c6.checkbox("custom initial guess", False)
        scheme_name = st.radio("Iteration function g", ["Newton-type (finite-difference slope, safeguarded)",
                                                       "Chord (fixed slope m)"], horizontal=True)
        x0 = st.number_input("initial guess x0", value=float(0.5 * (a_b + b_b)), format="%.6g") if custom else None
        r = successive_approximation(lambda z: it(z, extrapolate=False), float(y_star), (a_b, b_b), x0=x0,
                                     tol=float(tol), max_iter=int(max_iter), domain=it.domain,
                                     scheme="newton" if scheme_name.startswith("Newton") else "chord")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Status", "Converged" if r.converged else "Did not converge", border=True)
        s2.metric("Solution x", fmt_num(r.x, ".7g"), border=True)
        last_res = r.history[-1]["residual"] if r.history else np.nan
        s3.metric("Final |P(x) - y*|", fmt_num(last_res, ".2e"), border=True)
        s4.metric("Iterations", f"{len(r.history)}", border=True)

        (st.success if r.converged else st.error)(r.message)
        if r.g_description:
            st.caption(r.g_description)
        for w in r.warnings:
            st.warning(w)
        if r.other_branches:
            st.info("P - y* also changes sign in " + ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in r.other_branches)
                    + ": the solution found is valid only on the selected branch; uniqueness is not claimed.")
        if r.history:
            st.pyplot(plots.plot_convergence(r.history, float(y_star)))
            t = np.linspace(d0, d1, 400)
            figi = plots.plot_interpolants(it.x, it.y, {m_inv: (t, it(t))},
                                           query=(r.x, {m_inv: float(y_star)}) if np.isfinite(r.x) else None,
                                           title=f"Solution on interpolant: P(x) = y* = {y_star:.6g}", figsize=(9.0, 3.8))
            st.pyplot(figi)
            with st.expander("Iteration log table", expanded=False):
                show_table(r.history)


# ------------------------------------------------------------------------------------- 6 Learn tab
with tabs[5]:
    section_header("Reference & Intuition", "Formulas and theory")
    cols_f = st.columns(2)
    for idx_f, (title, tex) in enumerate(education.FORMULAS):
        with cols_f[idx_f % 2]:
            st.markdown(f'<div class="il-card"><div class="il-card-title">{html.escape(title)}</div></div>',
                        unsafe_allow_html=True)
            st.latex(tex)

    with st.expander("Worked example (hand-checkable)", expanded=False):
        st.markdown(education.worked_example())
    with st.expander("Applicability and limitations", expanded=True):
        st.table(education.APPLICABILITY)

    st.divider()
    section_header("Interactive Lab 1", "Runge phenomenon", education.RUNGE_TEXT)
    c1, c2, c3 = st.columns(3)
    rn = c1.slider("number of nodes n", 4, 30, 13, key="rn")
    rk = c2.selectbox("node placement", ["uniform", "random", "chebyshev"], key="rk")
    rf = c3.selectbox("function", ["1/(1+25*x^2)", "sin(3*x)", "abs(x)"], key="rf")
    fr = compile_expression(rf)
    xr = make_nodes(rk, -1.0, 1.0, rn, seed=3)
    tr = np.linspace(-1, 1, 700)
    its_r = {m: build(m, xr, fr(xr)) for m in ("Lagrange", "Piecewise linear", "Natural cubic spline")}
    r_errs = {m: reference_errors(tr, fr(tr), i(tr))["max |e|"] for m, i in its_r.items()}
    rk1, rk2, rk3 = st.columns(3)
    rk1.metric("Lagrange max |e|", fmt_num(r_errs["Lagrange"], ".3e"), border=True)
    rk2.metric("Piecewise linear max |e|", fmt_num(r_errs["Piecewise linear"], ".3e"), border=True)
    rk3.metric("Cubic spline max |e|", fmt_num(r_errs["Natural cubic spline"], ".3e"), border=True)
    st.pyplot(plots.plot_interpolants(xr, fr(xr), {m: (tr, i(tr)) for m, i in its_r.items()}, reference=(tr, fr(tr)),
                                      ylim=(-1.5, 2.0), title=f"{rk} nodes, n = {rn}"))

    st.divider()
    section_header("Interactive Lab 2", "Why interpolating noisy data does not remove noise", education.NOISE_TEXT)
    c1, c2, c3 = st.columns(3)
    nsd = c1.slider("noise sd", 0.0, 0.3, 0.1, 0.01)
    nn = c2.slider("nodes", 6, 25, 14, key="nn")
    nd = c3.slider("regression degree", 1, 8, 4)
    xs_n = np.linspace(-1, 1, nn)
    rng = np.random.default_rng(1)
    ys_n = np.sin(2 * xs_n) + rng.normal(0, nsd, nn)
    tn = np.linspace(-1, 1, 500)
    curves_n = {m: (tn, build(m, xs_n, ys_n)(tn)) for m in ("Lagrange", "Natural cubic spline")}
    curves_n[f"least-squares polynomial (degree {nd}) - NOT interpolation"] = (tn, polynomial_regression(xs_n, ys_n, nd)(tn))
    st.pyplot(plots.plot_interpolants(xs_n, ys_n, curves_n, reference=(tn, np.sin(2 * tn)), ylim=(-2, 2),
                                      title="Noisy samples of sin(2x): interpolants pass through the noise"))


# ------------------------------------------------------------------------------- 7 Application tab
with tabs[6]:
    section_header("Case Study", "Reconstructing missing sensor readings",
                   "Evaluating interpolation methods on irregularly timed diurnal temperature observations.")
    app_cols = st.columns(2)
    for idx_a, (k, v) in enumerate(education.APPLICATION_TEXT.items()):
        with app_cols[idx_a % 2]:
            st.markdown(
                f'<div class="il-card"><div class="il-card-title">{html.escape(str(k))}</div>'
                f'<div>{html.escape(str(v))}</div></div>',
                unsafe_allow_html=True,
            )

    every = st.slider("Hold out every k-th interior observation", 2, 6, 3, key="app_k")
    app_rows, (ax_, ay_, keep_, held_) = ex.application_holdout(every=every)
    by_app = {r["method"]: r for r in app_rows}
    a1, a2, a3 = st.columns(3)
    a1.metric("Cubic spline held-out max |e|", fmt_num(by_app.get("Natural cubic spline", {}).get("held-out max |e|"), ".3g") + " °C", border=True)
    a2.metric("Piecewise linear held-out max |e|", fmt_num(by_app.get("Piecewise linear", {}).get("held-out max |e|"), ".3g") + " °C", border=True)
    a3.metric("Lagrange held-out max |e|", fmt_num(by_app.get("Lagrange", {}).get("held-out max |e|"), ".3g") + " °C", border=True)

    show_table(app_rows)
    tt = np.linspace(ax_[0], ax_[-1], 400)
    its_app = {m: build(m, ax_[keep_], ay_[keep_]) for m in CORE_METHODS}
    cur = {m: (tt, it(tt)) for m, it in its_app.items()}
    st.pyplot(plots.plot_interpolants(ax_[keep_], ay_[keep_], cur, unused=(ax_[held_], ay_[held_]), ylim=(15, 32),
                                      title="Held-out readings (hollow) vs predictions", xlabel="hour of day",
                                      ylabel="temperature (deg C)"))
    st.caption("Hollow circles were withheld; the table reports prediction error at them. The high-degree global polynomial "
               "oscillates badly on irregular hours; low-order piecewise methods predict within a few tenths of a degree.")

    app_err_dict = {m: ay_[held_] - np.asarray(it(ax_[held_]), dtype=np.float64) for m, it in its_app.items()}
    st.pyplot(plots.plot_heldout_errors(ax_[held_], app_err_dict,
                                        title="Held-out temperature residuals (observed - predicted, °C)",
                                        xlabel="held-out hour of day"))

    full_sp = build("Natural cubic spline", ax_, ay_)
    full_ln = build("Piecewise linear", ax_, ay_)
    hrs = [h for h in range(25) if h not in set(np.round(ax_, 6))]
    st.markdown("**Estimates at hours without a reading** *(ESTIMATES, not measurements)*")
    show_table([{"hour": h, "spline estimate (deg C)": float(full_sp(h)), "linear estimate (deg C)": float(full_ln(h))} for h in hrs])


# ------------------------------------------------------------------------------------- 8 Export tab
with tabs[7]:
    section_header("Export Center", "Download tables, equations & figures",
                   "Tables and specialized figures appear here once their corresponding tab has generated them in this session.")
    if not VALID:
        need_valid("Export")
    else:
        col_data, col_plots, col_rep = st.columns(3)
        with col_data:
            st.markdown("**Data & tables (CSV)**")
            st.download_button("Dataset (CSV)", ds.to_csv(), file_name="dataset.csv", mime="text/csv", width="stretch")
            if CFG and "curves" in OUT:
                t0 = next(iter(OUT["curves"].values()))[0]
                cols = {"x": t0, **{m: c[1] for m, c in OUT["curves"].items()}}
                st.download_button("Interpolated curves (CSV)", export.columns_to_csv(cols), file_name="curves.csv",
                                   mime="text/csv", width="stretch")
                st.download_button("Query results (CSV)", export.rows_to_csv(OUT["query_rows"]),
                                   file_name="query_results.csv", mime="text/csv", width="stretch")
                for key, label, fname in (("newton_table", "Divided-difference table (CSV)", "divided_differences.csv"),
                                          ("spline_table", "Spline coefficients (CSV)", "spline_coefficients.csv"),
                                          ("metrics", "Error metrics (CSV)", "error_metrics.csv"),
                                          ("compare", "Method comparison (CSV)", "comparison.csv")):
                    if key in OUT:
                        st.download_button(label, export.rows_to_csv(OUT[key]), file_name=fname,
                                           mime="text/csv", width="stretch")

        with col_plots:
            st.markdown("**Plots & difference graphs (PNG / PDF)**")
            if CFG and "fig" in OUT:
                st.download_button("Main interpolation plot (PNG)", export.figure_bytes(OUT["fig"], "png"),
                                   file_name="interpolation.png", mime="image/png", width="stretch")
                st.download_button("Main interpolation plot (PDF)", export.figure_bytes(OUT["fig"], "pdf"),
                                   file_name="interpolation.pdf", mime="application/pdf", width="stretch")
            for key, label, fname in (
                ("fig_spacing", "Spacing profile chart (PNG)", "spacing_profile.png"),
                ("fig_newton_dd", "Divided-difference heatmap (PNG)", "divided_differences_heatmap.png"),
                ("fig_err", "Error plot (PNG)", "errors.png"),
                ("fig_compare", "Comparison dashboard (PNG)", "method_comparison.png"),
                ("fig_diff", "Pairwise difference graph (PNG)", "pairwise_difference.png"),
                ("fig_diff_breakdown", "Math vs impl difference chart (PNG)", "difference_breakdown.png"),
            ):
                if key in OUT:
                    st.download_button(label, export.figure_bytes(OUT[key], "png"),
                                       file_name=fname, mime="image/png", width="stretch")

        with col_rep:
            st.markdown("**Equations & representations (TXT)**")
            if CFG and ITS:
                st.download_button("Equations / representations (TXT)", export.equations_text(ITS, f"Dataset: {ds.name}"),
                                   file_name="equations.txt", mime="text/plain", width="stretch")
            else:
                st.caption("Select valid nodes and at least one method to export equations.")
