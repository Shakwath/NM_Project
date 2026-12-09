"""Matplotlib figures (object-oriented API, no pyplot state, safe inside Streamlit)."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import ScalarFormatter

COLORS = ["#2563eb", "#e11d48", "#059669", "#7c3aed", "#d97706", "#0891b2", "#475569"]
_BG = "#ffffff"
_AX_BG = "#fbfcfe"
_SPINE = "#cbd5e1"
_TEXT = "#1e293b"
_MUTED = "#475569"
_GRID = "#cbd5e1"


def color_for(name, names):
    names = list(names)
    return COLORS[names.index(name) % len(COLORS)] if name in names else "#0f172a"


def _style_ax(ax, grid_axis="both"):
    ax.set_facecolor(_AX_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_SPINE)
    ax.spines["bottom"].set_color(_SPINE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=_MUTED, labelsize=8.8, length=3.5, width=0.8)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.xaxis.label.set_fontsize(9.5)
    ax.yaxis.label.set_fontsize(9.5)
    ax.title.set_color(_TEXT)
    ax.title.set_fontsize(11)
    ax.title.set_fontweight("bold")
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.65, color=_GRID, alpha=0.75)
        ax.set_axisbelow(True)


def _style_legend(ax, loc="best", ncol=1, fontsize=8.4):
    h, l = ax.get_legend_handles_labels()
    if not h:
        return
    seen = dict(zip(l, h))
    leg = ax.legend(seen.values(), seen.keys(), fontsize=fontsize, loc=loc, ncol=ncol,
                    frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0",
                    borderpad=0.55, handlelength=1.8)
    for text in leg.get_texts():
        text.set_color(_TEXT)


def plot_interpolants(nodes_x, nodes_y, curves, *, unused=None, query=None, spans=None,
                      stencil=None, domain=None, reference=None, xlim=None, ylim=None,
                      title="", xlabel="x", ylabel="y", figsize=(9.2, 5.0)):
    """Nodes + interpolating curves. `query` = (q, {method: value}); `spans` = [(xl, xr, label)]
    highlighted active segments/stencils; `domain` shades extrapolation regions in grey."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax)
    names = list(curves)
    if reference is not None:
        ax.plot(reference[0], reference[1], color="#0f172a", ls="--", lw=1.45, alpha=0.72,
                zorder=2, label="reference f(x)")
    for name, (t, p) in curves.items():
        ax.plot(t, p, lw=2.1, color=color_for(name, names), alpha=0.95, zorder=3, label=name)
    ax.scatter(nodes_x, nodes_y, s=46, c="#0f172a", edgecolors="white", linewidths=0.9,
               zorder=5, label=f"nodes used ({len(nodes_x)})")
    if unused is not None and len(unused[0]):
        ax.scatter(unused[0], unused[1], s=48, facecolors="white", edgecolors="#64748b",
                   linewidths=1.4, zorder=5, label="nodes not used")
    if stencil is not None:
        ax.scatter(stencil[0], stencil[1], s=165, facecolors="none", edgecolors="#f59e0b",
                   lw=2.2, zorder=6, label="active stencil")
    for xl, xr, lab in spans or []:
        ax.axvspan(xl, xr, color="#f59e0b", alpha=0.11, zorder=1, label=lab)
    if domain is not None:
        lo, hi = ax.get_xlim() if xlim is None else xlim
        if lo < domain[0]:
            ax.axvspan(lo, domain[0], color="#94a3b8", alpha=0.15, zorder=0)
            ax.text(lo, 0.97, "  extrapolation", transform=ax.get_xaxis_transform(),
                    va="top", fontsize=8, color=_MUTED, fontweight="normal")
        if hi > domain[1]:
            ax.axvspan(domain[1], hi, color="#94a3b8", alpha=0.15, zorder=0)
            ax.text(hi, 0.97, "extrapolation  ", transform=ax.get_xaxis_transform(),
                    va="top", ha="right", fontsize=8, color=_MUTED, fontweight="normal")
    if query is not None:
        q, vals = query
        ax.axvline(q, color="#64748b", ls=":", lw=1.1, zorder=4)
        for name, v in vals.items():
            if v is not None and np.isfinite(v):
                ax.scatter([q], [v], marker="*", s=165, color=color_for(name, names),
                           edgecolors="#0f172a", linewidths=0.75, zorder=7)
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _style_legend(ax)
    fig.tight_layout()
    return fig


def plot_errors(t, errors, nodes_x=None, title="Interpolation error  e(x) = f(x) - P(x)", logabs=True,
                xlabel="x", figsize=(9.2, 6.0)):
    """Signed (top, diverging fill) and absolute (bottom) error across the domain."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    a1, a2 = fig.subplots(2, 1, sharex=True)
    for ax in (a1, a2):
        _style_ax(ax)
    names = list(errors)
    for name, e in errors.items():
        e = np.asarray(e, dtype=np.float64)
        c = color_for(name, names)
        a1.plot(t, e, color=c, lw=1.7, label=name, zorder=3)
        a1.fill_between(t, 0.0, e, color=c, alpha=0.09, zorder=2)
        a2.plot(t, np.abs(e), color=c, lw=1.7, label=name, zorder=3)
    a1.axhline(0, color="#334155", lw=0.9, zorder=2)
    if nodes_x is not None:
        for ax in (a1, a2):
            for xv in nodes_x:
                ax.axvline(xv, color="#94a3b8", lw=0.55, ls=":", alpha=0.65, zorder=1)
        a1.scatter(nodes_x, np.zeros_like(nodes_x, dtype=float), s=22, marker="|",
                   color="#0f172a", zorder=4, label="nodes")
    if logabs:
        vals = np.concatenate([np.abs(e[np.isfinite(e)]) for e in errors.values()]) if errors else np.array([1.0])
        if vals.size and vals.max() > 0:
            a2.set_yscale("log")
            pos = vals[vals > 0]
            lo = max(float(pos.min()) if pos.size else 1e-17, 1e-17) * 0.5
            a2.set_ylim(lo, float(vals.max()) * 2.2)
    a1.set_ylabel("signed error  f(x) - P(x)")
    a2.set_ylabel("|error|" + (" (log)" if logabs else ""))
    a2.set_xlabel(xlabel)
    a1.set_title(title)
    _style_legend(a1)
    fig.tight_layout()
    return fig


def plot_series(rows, xkey, ykey, groupkey, *, logy=False, logx=False, title="", xlabel=None, ylabel=None,
                figsize=(8.4, 4.8), markers=True):
    """One line per group from a list of row dicts."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax)
    groups = list(dict.fromkeys(r[groupkey] for r in rows))
    for i, g in enumerate(groups):
        pts = [(r[xkey], r[ykey]) for r in rows if r[groupkey] == g and np.isfinite(r[ykey])]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o" if markers else None, ms=4.5, markeredgecolor="white",
                    markeredgewidth=0.6, lw=1.8, color=COLORS[i % len(COLORS)], label=str(g))
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or xkey)
    ax.set_ylabel(ylabel or ykey)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, color=_GRID, alpha=0.7)
    _style_legend(ax)
    fig.tight_layout()
    return fig


def plot_convergence(history, y_target, title="Successive approximation"):
    """Dual-panel convergence: iterate trajectory (left) and log-residual decay (right)."""
    fig = Figure(figsize=(9.2, 3.8), facecolor=_BG)
    a1, a2 = fig.subplots(1, 2)
    _style_ax(a1)
    _style_ax(a2)
    ks = [h["k"] for h in history]
    xs = [h["x_k"] for h in history]
    a1.plot(ks, xs, "o-", ms=4.8, lw=1.8, color="#2563eb", markeredgecolor="white", markeredgewidth=0.6)
    if ks:
        a1.scatter([ks[-1]], [xs[-1]], marker="*", s=150, color="#059669", edgecolors="#0f172a",
                   linewidths=0.7, zorder=5, label=f"final x = {xs[-1]:.6g}")
        _style_legend(a1)
    a1.set_xlabel("iteration k")
    a1.set_ylabel("iterate x_k")
    a1.set_title(title)

    res = [(h["k"], h["residual"]) for h in history if np.isfinite(h["residual"]) and h["residual"] > 0]
    if res:
        rk, rv = zip(*res)
        a2.semilogy(rk, rv, "s-", ms=4.5, lw=1.8, color="#e11d48", markeredgecolor="white", markeredgewidth=0.6)
        floor = max(min(rv) * 0.25, 1e-18)
        a2.fill_between(rk, floor, rv, color="#e11d48", alpha=0.10)
        a2.annotate(f"{rv[-1]:.2e}", xy=(rk[-1], rv[-1]), xytext=(-8, 8), textcoords="offset points",
                    ha="right", fontsize=8.2, color="#9f1239", fontweight="bold")
    a2.set_xlabel("iteration k")
    a2.set_ylabel(f"|P(x_k) - y*|,  y* = {y_target:.6g}")
    a2.set_title("Residual decay (log scale)")
    a2.grid(True, which="both", linestyle="--", linewidth=0.6, color=_GRID, alpha=0.7)
    fig.tight_layout()
    return fig


# ========================================================================= specialized difference & diagnostic charts
def plot_spacing_profile(spacing_rows, title="Adjacent node spacing profile  h_i = x_(i+1) - x_i",
                         figsize=(8.8, 3.4)):
    """Color-coded bar chart of adjacent intervals highlighting large gaps and near-coincident nodes."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax, grid_axis="y")
    if not spacing_rows:
        ax.text(0.5, 0.5, "Need at least 2 points to show spacings", ha="center", va="center", color=_MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        return fig

    idx = np.arange(len(spacing_rows))
    hs = np.array([float(r["spacing h"]) for r in spacing_rows], dtype=float)
    flags = [r.get("flag", "") for r in spacing_rows]
    bar_colors = []
    for f in flags:
        if f in ("DUPLICATE", "near-coincident"):
            bar_colors.append("#e11d48")
        elif f == "large gap":
            bar_colors.append("#f59e0b")
        else:
            bar_colors.append("#2563eb")

    bars = ax.bar(idx, hs, width=0.68, color=bar_colors, edgecolor="white", linewidth=0.8, zorder=3)
    mean_h = float(np.mean(hs)) if hs.size else 0.0
    if mean_h > 0:
        ax.axhline(mean_h, color="#0f172a", ls="--", lw=1.2, zorder=4, label=f"mean h = {mean_h:.4g}")

    if len(idx) <= 18:
        labels = [f"[{r['x_i']:.3g}, {r['x_i+1']:.3g}]" for r in spacing_rows]
        ax.set_xticks(idx)
        ax.set_xticklabels(labels, rotation=28 if len(idx) > 6 else 0, ha="right" if len(idx) > 6 else "center",
                           fontsize=8)
    else:
        ax.set_xlabel("interval index i")

    # Legend entries with true Patch colors
    handles = []
    if mean_h > 0:
        handles.append(Line2D([0], [0], color="#0f172a", ls="--", lw=1.2, label=f"mean h = {mean_h:.4g}"))
    handles.append(Patch(facecolor="#2563eb", edgecolor="white", label="normal spacing"))
    if any(f == "large gap" for f in flags):
        handles.append(Patch(facecolor="#f59e0b", edgecolor="white", label="large gap (> 3x median)"))
    if any(f in ("DUPLICATE", "near-coincident") for f in flags):
        handles.append(Patch(facecolor="#e11d48", edgecolor="white", label="near-coincident / duplicate"))

    if len(bars) <= 12:
        for b, h in zip(bars, hs):
            ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.3g}", ha="center", va="bottom",
                    fontsize=7.8, color=_TEXT)

    ax.margins(y=0.14)
    ax.set_ylabel("spacing  h_i")
    ax.set_title(title)
    leg = ax.legend(handles=handles, fontsize=8.4, loc="best", frameon=True,
                    facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", borderpad=0.55)
    for text in leg.get_texts():
        text.set_color(_TEXT)
    fig.tight_layout()
    return fig


def plot_divided_differences(x, table, title="Newton divided-difference triangle  f[x_i, ..., x_(i+k)]",
                             figsize=(9.0, 4.4)):
    """Annotated triangular heatmap of divided differences with signed log color compression.

    Row 0 (the coefficients c_k used in the Newton polynomial) is highlighted with an indigo frame."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    T = np.asarray(table, dtype=np.float64)
    n = T.shape[0]

    # Signed log1p transform preserves sign and compresses extreme magnitudes cleanly
    with np.errstate(invalid="ignore"):
        scaled = np.sign(T) * np.log1p(np.abs(T))
    finite = scaled[np.isfinite(scaled)]
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    if vmax == 0.0:
        vmax = 1.0

    masked = np.ma.masked_invalid(scaled)
    cm = colormaps["RdBu_r"].with_extremes(bad="#f1f5f9")
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    im = ax.imshow(masked, cmap=cm, norm=norm, aspect="auto", interpolation="nearest")

    # Draw subtle cell grid
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels([f"k={k}" for k in range(n)], fontsize=8.5, color=_TEXT)
    ax.set_yticklabels([f"i={i} (x={float(x[i]):.3g})" for i in range(n)], fontsize=8.3, color=_TEXT)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_color(_SPINE)

    # Highlight top row (Newton basis coefficients c_k = T[0, k])
    ax.add_patch(Rectangle((-0.48, -0.48), n - 0.04, 0.96, fill=False,
                           edgecolor="#1e3a8a", linewidth=2.2, zorder=5))

    if n <= 11:
        fsize = 8.4 if n <= 7 else 7.1
        for i in range(n):
            for k in range(n - i):
                val = T[i, k]
                if np.isfinite(val):
                    intensity = abs(scaled[i, k]) / vmax
                    txt_color = "white" if intensity > 0.56 else "#0f172a"
                    weight = "bold" if i == 0 else "normal"
                    ax.text(k, i, f"{val:.3g}", ha="center", va="center",
                            fontsize=fsize, color=txt_color, fontweight=weight)

    cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cb.set_label("signed log(1 + |f[...]|)", fontsize=8.5, color=_TEXT)
    cb.ax.tick_params(labelsize=8, colors=_MUTED)
    cb.outline.set_edgecolor(_SPINE)

    ax.set_xlabel("divided-difference order k  (highlighted top row = Newton coefficients c_k)")
    ax.set_title(title, fontsize=11, fontweight="bold", color=_TEXT, pad=10)
    fig.tight_layout()
    return fig


def plot_term_contributions(labels, terms, cumulative=None, title="Term-by-term contributions at query x",
                            ylabel="Value", figsize=(8.8, 3.6)):
    """Signed bar chart of individual terms overlaid with cumulative running sum."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax, grid_axis="y")
    terms = np.asarray(terms, dtype=np.float64)
    idx = np.arange(len(terms))
    colors = ["#059669" if v >= 0 else "#e11d48" for v in terms]

    ax.bar(idx, terms, width=0.58, color=colors, alpha=0.86, edgecolor="white", linewidth=0.8,
           zorder=3, label="individual term")
    ax.axhline(0, color="#334155", lw=0.9, zorder=2)

    if cumulative is not None:
        cum = np.asarray(cumulative, dtype=np.float64)
        ax.plot(idx, cum, "o-", color="#1e3a8a", lw=2.0, ms=5.5, markerfacecolor="white",
                markeredgewidth=1.8, zorder=5, label="running sum P(x)")
        if len(cum):
            ax.scatter([idx[-1]], [cum[-1]], marker="*", s=170, color="#f59e0b",
                       edgecolors="#0f172a", linewidths=0.8, zorder=6,
                       label=f"final P(x) = {cum[-1]:.6g}")

    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=24 if len(labels) > 8 else 0,
                       ha="right" if len(labels) > 8 else "center", fontsize=8.3)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _style_legend(ax)
    fig.tight_layout()
    return fig


def plot_pairwise_difference(t, diff, name_a, name_b, nodes_x=None, query=None, xlabel="x",
                             title=None, figsize=(9.2, 4.1)):
    """Diverging filled-area difference graph for D(x) = P_A(x) - P_B(x)."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax)

    t = np.asarray(t, dtype=np.float64)
    diff = np.asarray(diff, dtype=np.float64)
    valid = np.isfinite(diff)

    ax.axhline(0, color="#334155", lw=1.0, zorder=2)
    if valid.any():
        ax.fill_between(t, 0.0, diff, where=valid & (diff >= 0), interpolate=True,
                        color="#2563eb", alpha=0.22, label=f"{name_a} > {name_b} (+)")
        ax.fill_between(t, 0.0, diff, where=valid & (diff < 0), interpolate=True,
                        color="#e11d48", alpha=0.22, label=f"{name_a} < {name_b} (-)")
        ax.plot(t, diff, color="#0f172a", lw=1.6, zorder=3, label="D(x) = P_A(x) - P_B(x)")

        peak_i = int(np.nanargmax(np.abs(diff)))
        peak_x, peak_y = float(t[peak_i]), float(diff[peak_i])
        ax.scatter([peak_x], [peak_y], s=70, color="#f59e0b", edgecolors="#0f172a",
                   linewidths=0.9, zorder=6, label=f"max |D| = {abs(peak_y):.3e}")
        mid_x = 0.5 * (float(t[0]) + float(t[-1]))
        offset_x = -12 if peak_x > mid_x else 14
        ha_align = "right" if peak_x > mid_x else "left"
        offset_y = -28 if peak_y >= 0 else 18
        ax.annotate(f"max |D| = {abs(peak_y):.3e}\nat x = {peak_x:.4g}",
                    xy=(peak_x, peak_y), xytext=(offset_x, offset_y), textcoords="offset points",
                    ha=ha_align, fontsize=8.1, color=_TEXT, fontweight="normal",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0))
        ax.margins(y=0.16)

    if nodes_x is not None and len(nodes_x):
        ax.scatter(nodes_x, np.zeros(len(nodes_x)), s=34, marker="D", color="#0f172a",
                   edgecolors="white", linewidths=0.7, zorder=5, label="shared nodes (D = 0)")

    if query is not None:
        q, dq = query
        if np.isfinite(q):
            ax.axvline(q, color="#64748b", ls=":", lw=1.1, zorder=4)
            if dq is not None and np.isfinite(dq):
                ax.scatter([q], [dq], marker="*", s=165, color="#7c3aed",
                           edgecolors="#0f172a", linewidths=0.75, zorder=7,
                           label=f"query D({q:g}) = {dq:.3e}")

    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-3, 3))
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("P_A(x) - P_B(x)")
    ax.set_title(title or f"Pointwise difference: ({name_a}) - ({name_b})")
    _style_legend(ax)
    fig.tight_layout()
    return fig


def plot_difference_breakdown(cmp_rows, eps=None,
                              title="Mathematical vs implementation differences (max |diff|, log scale)",
                              figsize=(9.2, 3.6)):
    """Log-scale horizontal bar chart distinguishing rounding/implementation differences from mathematical ones."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax, grid_axis="x")

    if not cmp_rows:
        ax.text(0.5, 0.5, "Select multiple methods to compare differences", ha="center", va="center", color=_MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        return fig

    labels = [r["comparison"] for r in cmp_rows]
    vals = [float(r["max |difference|"]) for r in cmp_rows]
    meanings = [str(r.get("meaning", "")) for r in cmp_rows]

    floor = 1e-17
    plot_vals = [max(v, floor) if np.isfinite(v) else floor for v in vals]
    colors = ["#ea580c" if "mathematics" in m.lower() or "different" in m.lower() else "#4f46e5"
              for m in meanings]

    y = np.arange(len(labels))
    bars = ax.barh(y, plot_vals, height=0.56, color=colors, alpha=0.88, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6, color=_TEXT)
    ax.invert_yaxis()

    xmax = max(plot_vals + ([eps] if eps else []))
    ax.set_xlim(floor * 0.5, max(xmax * 45.0, 1e-12))

    handles = []
    if eps is not None and eps > 0:
        ax.axvline(eps, color="#0f172a", ls="--", lw=1.25, zorder=4)
        handles.append(Line2D([0], [0], color="#0f172a", ls="--", lw=1.25, label=f"machine eps (~{eps:.1e})"))
    handles.append(Patch(facecolor="#4f46e5", edgecolor="white", label="implementation / rounding only"))
    if any("#ea580c" == c for c in colors):
        handles.append(Patch(facecolor="#ea580c", edgecolor="white", label="genuinely different mathematics"))

    for b, raw_v, pv in zip(bars, vals, plot_vals):
        tag = "0 (exact)" if raw_v == 0 else f"{raw_v:.3e}"
        ax.text(pv * 1.4, b.get_y() + b.get_height() / 2, tag, va="center", ha="left",
                fontsize=8.3, color=_TEXT, fontweight="normal")

    ax.set_xlabel("max |P_1(x) - P_2(x)| across domain (log scale)")
    ax.set_title(title, pad=28)
    ax.grid(True, which="both", axis="x", linestyle="--", linewidth=0.6, color=_GRID, alpha=0.7)
    leg = ax.legend(handles=handles, fontsize=8.3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                    ncol=len(handles), frameon=True, facecolor="white", framealpha=0.94, edgecolor="#e2e8f0")
    for text in leg.get_texts():
        text.set_color(_TEXT)
    fig.tight_layout()
    return fig


def plot_heldout_errors(x_held, err_dict, title="Held-out prediction residuals  e_j = observed - predicted",
                        xlabel="held-out x", figsize=(9.2, 4.1)):
    """Grouped signed bar chart at held-out locations (auto-symlog when methods span orders of magnitude)."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax, grid_axis="y")

    x_held = np.asarray(x_held, dtype=np.float64)
    names = list(err_dict)
    n_pts, n_m = len(x_held), len(names)
    if n_pts == 0 or n_m == 0:
        ax.text(0.5, 0.5, "No held-out residuals to display", ha="center", va="center", color=_MUTED)
        fig.tight_layout()
        return fig

    pos = np.arange(n_pts)
    total_w = 0.78
    bar_w = total_w / max(n_m, 1)

    all_abs = []
    for j, name in enumerate(names):
        e = np.asarray(err_dict[name], dtype=np.float64)
        finite = np.abs(e[np.isfinite(e)])
        if finite.size:
            all_abs.append(finite)
        offset = (j - (n_m - 1) / 2.0) * bar_w
        ax.bar(pos + offset, np.nan_to_num(e, nan=0.0), width=bar_w * 0.92,
               color=color_for(name, names), alpha=0.88, edgecolor="white", linewidth=0.6,
               zorder=3, label=name)

    ax.axhline(0, color="#334155", lw=0.95, zorder=2)

    if all_abs:
        cat = np.concatenate(all_abs)
        pos_vals = cat[cat > 0]
        if pos_vals.size and float(pos_vals.max()) / max(float(np.median(pos_vals)), 1e-15) > 25.0:
            linthresh = max(float(np.percentile(pos_vals, 35)), 1e-12)
            ax.set_yscale("symlog", linthresh=linthresh)
            ax.set_ylabel("signed residual (symlog scale)")
        else:
            ax.set_ylabel("signed residual  y_obs - P(x)")
    else:
        ax.set_ylabel("signed residual  y_obs - P(x)")

    ax.set_xticks(pos)
    ax.set_xticklabels([f"{xv:.4g}" for xv in x_held], rotation=22 if n_pts > 7 else 0,
                       ha="right" if n_pts > 7 else "center", fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _style_legend(ax)
    fig.tight_layout()
    return fig


def plot_method_comparison(rows, title="Method comparison dashboard", figsize=(9.6, 3.8)):
    """Multi-panel horizontal bar chart comparing accuracy, shape oscillation, and runtime."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    if not rows:
        ax = fig.subplots()
        ax.text(0.5, 0.5, "No methods to compare", ha="center", va="center", color=_MUTED)
        fig.tight_layout()
        return fig

    has_err = "RMSE" in rows[0] and any(np.isfinite(r.get("RMSE", np.nan)) for r in rows)
    n_panels = 3 if has_err else 2
    axes = fig.subplots(1, n_panels, sharey=True)
    if n_panels == 1:
        axes = [axes]

    methods = [r["method"] for r in rows]
    y = np.arange(len(methods))
    colors = [color_for(m, methods) for m in methods]

    p = 0
    if has_err:
        ax = axes[p]
        _style_ax(ax, grid_axis="x")
        vals = [max(float(r.get("RMSE", 0.0)), 1e-17) if np.isfinite(r.get("RMSE", np.nan)) else 1e-17 for r in rows]
        ax.barh(y, vals, height=0.58, color=colors, alpha=0.88, edgecolor="white", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("RMSE (log, lower is better)")
        ax.set_title("Predictive RMSE")
        for yi, r, pv in zip(y, rows, vals):
            raw = r.get("RMSE", np.nan)
            txt = f"{raw:.2e}" if np.isfinite(raw) else "n/a"
            ax.text(pv * 1.25, yi, txt, va="center", ha="left", fontsize=7.8, color=_TEXT)
        ax.set_xlim(min(vals) * 0.3, max(vals) * 35.0)
        p += 1

    # Shape / variation ratio panel
    ax = axes[p]
    _style_ax(ax, grid_axis="x")
    vratios = [float(r.get("variation ratio", 1.0)) if np.isfinite(r.get("variation ratio", np.nan)) else 0.0 for r in rows]
    ax.barh(y, vratios, height=0.58, color=colors, alpha=0.88, edgecolor="white", zorder=3)
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.0, zorder=4, label="linear = 1.0")
    if max(vratios, default=1.0) > 15.0:
        ax.set_xscale("log")
        ax.set_xlim(0.5, max(vratios) * 5.0)
    else:
        ax.set_xlim(0, max(vratios + [1.2]) * 1.25)
    for yi, v in zip(y, vratios):
        ax.text(v * 1.04 + (0.03 if max(vratios, default=1.0) <= 15.0 else 0.0), yi, f"{v:.3g}",
                va="center", ha="left", fontsize=7.8, color=_TEXT)
    ax.set_xlabel("variation ratio (1 = piecewise linear)")
    ax.set_title("Oscillation / variation")
    p += 1

    # Timing stacked bar panel
    ax = axes[p]
    _style_ax(ax, grid_axis="x")
    c_ms = np.array([float(r.get("construct ms", 0.0)) for r in rows])
    e_ms = np.array([float(r.get("evaluate ms", 0.0)) for r in rows])
    ax.barh(y, c_ms, height=0.58, color="#2563eb", alpha=0.85, edgecolor="white", zorder=3, label="construct")
    ax.barh(y, e_ms, left=c_ms, height=0.58, color="#0891b2", alpha=0.85, edgecolor="white", zorder=3, label="evaluate")
    totals = c_ms + e_ms
    ax.set_xlim(0, max(float(totals.max()) if totals.size else 1.0, 1e-4) * 1.28)
    for yi, tot in zip(y, totals):
        ax.text(tot * 1.03, yi, f"{tot:.2f} ms", va="center", ha="left", fontsize=7.8, color=_TEXT)
    ax.set_xlabel("median runtime (ms)")
    ax.set_title("Runtime (construct + eval)")
    _style_legend(ax, loc="lower right", fontsize=7.6)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods, fontsize=8.6, color=_TEXT)
    axes[0].invert_yaxis()
    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=_TEXT, y=1.01)
    fig.tight_layout()
    return fig


def plot_noise_amplification(rows, title="Noise amplification  max|P_noisy - P_clean| / sigma",
                             figsize=(8.8, 3.6)):
    """Grouped horizontal bar chart comparing mean and max noise amplification per method."""
    fig = Figure(figsize=figsize, facecolor=_BG)
    ax = fig.subplots()
    _style_ax(ax, grid_axis="x")
    if not rows:
        ax.text(0.5, 0.5, "No noise sensitivity data", ha="center", va="center", color=_MUTED)
        fig.tight_layout()
        return fig

    methods = [r["method"] for r in rows]
    mean_a = np.array([float(r.get("mean amplification", 0.0)) for r in rows])
    max_a = np.array([float(r.get("max amplification", 0.0)) for r in rows])
    y = np.arange(len(methods))
    h = 0.34

    ax.barh(y - h / 2, mean_a, height=h, color="#2563eb", alpha=0.88, edgecolor="white", zorder=3, label="mean amplification")
    ax.barh(y + h / 2, max_a, height=h, color="#e11d48", alpha=0.82, edgecolor="white", zorder=3, label="max amplification")
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.1, zorder=4, label="1.0x (no amplification)")

    top = float(max(max_a.max(initial=1.0), mean_a.max(initial=1.0)))
    if top > 15.0:
        ax.set_xscale("log")
        ax.set_xlim(max(0.5, float(min(mean_a.min(initial=1.0), 0.5))), top * 4.5)
    else:
        ax.set_xlim(0, top * 1.25)

    for yi, ma, xa in zip(y, mean_a, max_a):
        ax.text(xa * 1.05 + (0.04 if top <= 15.0 else 0.0), yi + h / 2, f"{xa:.2f}x",
                va="center", ha="left", fontsize=7.8, color="#9f1239")

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=8.6, color=_TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("amplification factor (lower is better)")
    ax.set_title(title)
    _style_legend(ax, loc="lower right")
    fig.tight_layout()
    return fig
