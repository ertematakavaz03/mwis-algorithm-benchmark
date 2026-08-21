"""
Draws the figures used in the report from results/summary.json into figures/.

The same colour always means the same thing across figures: blue is the
heuristic or the sparse regime, orange is the exact solver or the denser
regime, green is the third series.  Every series also has its own marker and
line style so the figures still work in greyscale.  Fitted lines are dashed so
they are not mistaken for measurements.
"""

from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

# --- design tokens (validated categorical palette, light surface) ----------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
INK_MUTED = "#8a8880"
GRID = "#e4e3de"
S1 = "#2a78d6"   # blue    - heuristic / sparse
S2 = "#eb6834"   # orange  - exact solver / dense
S3 = "#1baf7a"   # aqua    - third series
S4 = "#eda100"   # yellow  - fourth series
FIT = "#52514e"  # fitted lines are ink, not a series colour

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_SOFT,
    "axes.labelsize": 10,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


def style(ax, title, xlabel, ylabel, subtitle=None):
    ax.set_title(title, loc="left", pad=16 if subtitle else 10)
    if subtitle:
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=9,
                color=INK_MUTED, ha="left", va="bottom")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def tidy_log(ax, axis="both"):
    """Minor ticks without labels keep a log axis readable but recessive."""
    if axis in ("x", "both"):
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("y", "both"):
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
        ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, HERE)}")
    return path


def load():
    with open(os.path.join(RESULTS, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def series(rows, key="mean"):
    return [r["n"] for r in rows], [r[key] for r in rows]


def errbars(rows):
    return [r["half_width"] for r in rows]



# --------------------------------------------------------------------------- #
# Figure 1 - worked examples for Section 1.4
# --------------------------------------------------------------------------- #

def fig_examples(S=None):
    """Four small hand-checkable instances, with the optimum highlighted."""
    import math as _m
    from mwis import brute_force, generator as gen

    def ring(k, r, cx=0.0, cy=0.0, start=_m.pi / 2):
        return [(cx + r * _m.cos(start + 2 * _m.pi * i / k),
                 cy + r * _m.sin(start + 2 * _m.pi * i / k)) for i in range(k)]

    panels = [
        {
            "title": "(a) Path $P_4$ — the greedy rule is not optimal",
            "inst": gen.path_graph(4, weights=[4, 7, 6, 2]),
            "pos": [(-1.8, 0.0), (-0.6, 0.0), (0.6, 0.0), (1.8, 0.0)],
            "note": "greedy takes $v_2$ (ratio 7/3) and reaches only 9;\n"
                    "the optimum is $\\{v_1, v_3\\}$",
        },
        {
            "title": "(b) Star $S_5$ — the heaviest vertex is a trap",
            "inst": gen.star_graph(5, weights=[9, 5, 5, 5, 5]),
            "pos": [(0.0, 0.0)] + ring(4, 1.25),
            "note": "taking the heaviest vertex $v_1$ gives 9;\n"
                    "the four leaves together give 20",
        },
        {
            "title": "(c) Complete graph $K_5$ — at most one vertex",
            "inst": gen.complete_graph(5, weights=[4, 11, 9, 2, 6]),
            "pos": ring(5, 1.25),
            "note": "every independent set has size $\\leq 1$,\n"
                    "so the optimum is the single heaviest vertex",
        },
        {
            "title": "(d) Disconnected — components decompose",
            "inst": gen.disjoint_union(gen.complete_graph(3, weights=[5, 1, 1]),
                                       gen.empty_graph(2, weights=[2, 4])),
            "pos": ring(3, 0.85, cx=-1.15) + [(1.35, 0.7), (1.35, -0.7)],
            "note": "each component is solved on its own:\n"
                    "5 from the triangle, 2 + 4 from the isolated pair",
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.6))
    for ax, panel in zip(axes.ravel(), panels):
        inst, pos = panel["inst"], panel["pos"]
        chosen, opt = brute_force.solve(inst)
        chosen = set(chosen)

        for u, v in inst.edges():
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color="#c9c8c2", linewidth=1.8, zorder=1)

        for v in range(inst.n):
            x, y = pos[v]
            picked = v in chosen
            ax.scatter([x], [y], s=680,
                       color=S1 if picked else SURFACE,
                       edgecolors=S1 if picked else "#a8a69e",
                       linewidths=2.2, zorder=2)
            ax.text(x, y, f"{inst.weights[v]:g}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="#ffffff" if picked else INK, zorder=3)
            ax.text(x, y - 0.34, f"$v_{{{v + 1}}}$", ha="center", va="top",
                    fontsize=8.5, color=INK_MUTED, zorder=3)

        # Identical limits in every panel, so "equal aspect" cannot distort one.
        ax.set_xlim(-2.45, 2.45)
        ax.set_ylim(-1.75, 1.55)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(panel["title"], loc="center", fontsize=10.5,
                     color=INK, pad=4)
        ax.text(0.5, -0.015, f"OPT = {opt:g}", transform=ax.transAxes,
                ha="center", va="top", fontsize=9.5, color=INK,
                fontweight="bold")
        ax.text(0.5, -0.10, panel["note"], transform=ax.transAxes,
                ha="center", va="top", fontsize=8.8, color=INK_SOFT,
                linespacing=1.45)

    fig.suptitle("Figure 1  Worked examples — labels inside vertices are weights; "
                 "filled vertices form an optimal solution",
                 x=0.5, y=0.985, ha="center", fontsize=11.5,
                 fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.90, bottom=0.04, hspace=0.42, wspace=0.06)
    return save(fig, "fig01_examples.png")


# --------------------------------------------------------------------------- #
# Figure 2 - heuristic running time, both regimes, log-log with fitted lines
# --------------------------------------------------------------------------- #

def fig_runtime_loglog(S):
    fig, ax = plt.subplots(figsize=(7.4, 5.0))

    for rows, fit, colour, marker, label, dash in [
        (S["e1_sparse"]["measurements"], S["e1_sparse"]["fit"], S1, "o",
         "Sparse:  avg degree = 10   (m = Θ(n))", (0, (6, 3))),
        (S["e2_dense"]["measurements"], S["e2_dense"]["fit"], S2, "s",
         "Dense:  p = 0.1   (m = Θ(n²))", (0, (2, 2))),
    ]:
        ns, ts = series(rows)
        ax.errorbar(ns, ts, yerr=errbars(rows), fmt=marker, color=colour,
                    markersize=6, capsize=3, elinewidth=1.4, linewidth=0,
                    markeredgecolor=SURFACE, markeredgewidth=1.2,
                    label=label, zorder=3)
        xs = [min(ns), max(ns)]
        ys = [fit["constant"] * x ** fit["exponent"] for x in xs]
        ax.plot(xs, ys, linestyle=dash, color=FIT, linewidth=1.6, zorder=2,
                label=f"fit:  T = {fit['constant']:.2e}·n^{fit['exponent']:.3f}"
                      f"   (R² = {fit['r2']:.4f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    tidy_log(ax)
    style(ax, "Figure 2  Greedy heuristic running time (log-log)",
          "n  (number of vertices)", "mean running time  (seconds)",
          "error bars = 95% confidence interval; every point satisfies b/a < 0.1")
    # matplotlib groups plain lines before error-bar containers, so reorder to
    # "measurement, then its fit" for each regime.
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 3, 1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", labelcolor=INK_SOFT)
    return save(fig, "fig02_runtime_loglog.png")


# --------------------------------------------------------------------------- #
# Figure 3 - measurement precision: b/a against the 0.1 requirement
# --------------------------------------------------------------------------- #

def fig_precision(S):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))

    for rows, colour, marker, label in [
        (S["e1_sparse"]["measurements"], S1, "o", "Sparse (avg degree = 10)"),
        (S["e2_dense"]["measurements"], S2, "s", "Dense (p = 0.1)"),
    ]:
        ns = [r["n"] for r in rows]
        rel = [r["rel_half_width"] for r in rows]
        # No connecting line: b/a is scatter around the achieved precision,
        # not a trend, and a line would invent one.
        ax.plot(ns, rel, marker=marker, color=colour, markeredgecolor=SURFACE,
                markeredgewidth=1.2, linewidth=0, label=label, zorder=3)

    ax.axhspan(0, 0.10, color="#eef3ea", zorder=0)
    ax.axhline(0.10, color=INK, linestyle=(0, (5, 3)), linewidth=1.6, zorder=2)
    ax.text(0.99, 0.104, "requirement:  b / a < 0.1", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=9, color=INK)
    ax.set_xscale("log")
    tidy_log(ax, axis="x")
    ax.set_ylim(0, 0.13)
    style(ax, "Figure 3  Confidence-interval precision of every timing point",
          "n  (number of vertices)", "relative half-width  b / a",
          "all measurements clear the required precision at the 95% confidence level")
    ax.legend(loc="upper left", labelcolor=INK_SOFT)
    return save(fig, "fig03_precision_ba.png")


# --------------------------------------------------------------------------- #
# Figure 4 - exact solvers grow exponentially (semi-log linearises them)
# --------------------------------------------------------------------------- #

def fig_exact(S):
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for key, colour, marker, label, dash in [
        ("enumeration", S2, "s", "Subset enumeration, p = 0.5", (0, (2, 2))),
        ("bnb_sparse", S3, "^", "Branch & bound, p = 0.1  (hard case)", (0, (1, 2))),
        ("bnb_dense", S1, "o", "Branch & bound, p = 0.5", (0, (6, 3))),
    ]:
        rows = S["e3_exact"][key]["measurements"]
        fit = S["e3_exact"][key]["fit"]
        ns, ts = series(rows)
        ax.errorbar(ns, ts, yerr=errbars(rows), fmt=marker, color=colour,
                    markersize=6, capsize=3, elinewidth=1.4, linewidth=0,
                    markeredgecolor=SURFACE, markeredgewidth=1.2,
                    label=f"{label}   — base {fit['base']:.3f}", zorder=3)
        xs = [min(ns), max(ns)]
        ax.plot(xs, [fit["constant"] * fit["base"] ** x for x in xs],
                linestyle=dash, color=FIT, linewidth=1.4, zorder=2)

    ax.set_yscale("log")
    tidy_log(ax, axis="y")
    style(ax, "Figure 4  Exact solvers: running time is exponential in n",
          "n  (number of vertices)", "mean running time  (seconds, log scale)",
          "a straight line on a semi-log axis means T = c·baseⁿ; dashed lines are the fits")
    ax.legend(loc="lower right", labelcolor=INK_SOFT)
    return save(fig, "fig04_exact_runtime.png")


# --------------------------------------------------------------------------- #
# Figure 5 - solution quality against n, one line per density
# --------------------------------------------------------------------------- #

def fig_quality_vs_n(S):
    rows = S["e4_quality_vs_n"]["rows"]
    ps = sorted({r["p"] for r in rows})
    colours = {0.1: S1, 0.3: S2, 0.5: S3, 0.7: S4}
    markers = {0.1: "o", 0.3: "s", 0.5: "^", 0.7: "D"}

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for p in ps:
        sub = sorted([r for r in rows if r["p"] == p], key=lambda r: r["n"])
        ns = [r["n"] for r in sub]
        ys = [r["greedy_ratio_mean"] for r in sub]
        err = [r["greedy_ratio_ci_half_width"] for r in sub]
        ax.errorbar(ns, ys, yerr=err, marker=markers[p], color=colours[p],
                    markeredgecolor=SURFACE, markeredgewidth=1.2, capsize=2.5,
                    elinewidth=1.1, label=f"p = {p}", zorder=3)
        # Direct label so identity never depends on colour alone.
        ax.annotate(f"p = {p}", (ns[-1], ys[-1]), textcoords="offset points",
                    xytext=(8, -2), fontsize=9, color=INK_SOFT, va="center")

    ax.axhline(1.0, color=INK_MUTED, linewidth=1.0, linestyle=(0, (5, 4)))
    ax.text(4, 1.001, "optimal", fontsize=8.5, color=INK_MUTED, va="bottom")
    ax.set_xlim(3, 27)
    ax.set_ylim(0.905, 1.006)
    style(ax, "Figure 5  Solution quality of the greedy heuristic",
          "n  (number of vertices)", "mean quality ratio  ALG / OPT",
          f"exact optimum as ground truth; {S['e4_quality_vs_n']['trials']} "
          "random instances per point, error bars = 95% CI")
    ax.legend(loc="lower left", labelcolor=INK_SOFT, ncol=2)
    return save(fig, "fig05_quality_vs_n.png")


# --------------------------------------------------------------------------- #
# Figure 6 - quality against density, and the two selection rules
# --------------------------------------------------------------------------- #

def fig_quality_vs_density(S):
    rows = sorted(S["e5_quality_vs_density"]["rows"], key=lambda r: r["p"])
    ps = [r["p"] for r in rows]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    for key, colour, marker, label in [
        ("greedy_ratio", S1, "o", "Greedy on w(v)/(1+deg v)"),
        ("greedy_weight", S2, "s", "Greedy on w(v) only"),
    ]:
        ys = [r[f"{key}_mean"] for r in rows]
        err = [r[f"{key}_ci_half_width"] for r in rows]
        ax.errorbar(ps, ys, yerr=err, marker=marker, color=colour,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, capsize=2.5,
                    elinewidth=1.1, label=label, zorder=3)
        ax2.plot(ps, [r[f"{key}_optimal_pct"] for r in rows], marker=marker,
                 color=colour, markeredgecolor=SURFACE, markeredgewidth=1.2,
                 label=label, zorder=3)

    ax.axhline(1.0, color=INK_MUTED, linewidth=1.0, linestyle=(0, (5, 4)))
    style(ax, "Figure 6a  Quality vs graph density",
          "edge probability  p", "mean quality ratio  ALG / OPT",
          f"n = {S['e5_quality_vs_density']['n']}, "
          f"{S['e5_quality_vs_density']['trials']} instances per point")
    ax.legend(loc="lower left", labelcolor=INK_SOFT)

    style(ax2, "Figure 6b  How often the heuristic is exactly optimal",
          "edge probability  p", "instances solved optimally  (%)",
          "same runs as 6a")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper right", labelcolor=INK_SOFT)

    fig.tight_layout()
    return save(fig, "fig06_quality_vs_density.png")


# --------------------------------------------------------------------------- #

def main():
    S = load()
    print("Rendering figures:")
    fig_examples(S)
    fig_runtime_loglog(S)
    fig_precision(S)
    fig_exact(S)
    fig_quality_vs_n(S)
    fig_quality_vs_density(S)
    print(f"\nAll figures written to {FIGURES}/")


if __name__ == "__main__":
    main()
