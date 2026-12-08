"""
make_figure4.py
===============

Produces Table 3 and Figure 4 of the manuscript (Sec. 6): the manifold-
integrated hierarchy computation on three explicit ansatz families.

Usage
  python make_figure4.py                  full sweep; writes figure4_data.json
                                          and fig4_phase_diagram.pdf/.png
  python make_figure4.py --plot-only      redraw only, no recomputation; reads
                                          ./figure4_data.json if present, else
                                          results/figure4_data.json (archived)
  python make_figure4.py --plot-only --data PATH
                                          redraw from an explicit data file

Panels
  (a) the strict rank hierarchy dim g >= dim O_x >= rank F_Q >= rank F_C
      for three families at matched depth, with the finite-N effective
      dimension d_{N,gamma} shown separately: it is NOT a rung of the
      hierarchy and may exceed rank F_C at finite N;
  (b) d_{N,gamma} against sample budget N; dotted lines are the asymptotic
      (N -> infinity) Fisher-rank limits rank F_C;
  (c) effective-dimension-to-rank ratio d_{N,gamma}/rank F_C in the
      (p / dim O_x, N) plane, interpolated between discrete circuit
      configurations (L in the layer grid x the N grid). The unit contour
      marks equality of two diagnostics, not a physical phase transition.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from expressivity_metrics import (FAMILIES, effective_dimension,
                                  effective_dimension_bootstrap_se, evaluate,
                                  spearman_tie_aware)

N_GRID = [50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
GAMMA = 1.0
N_THETA = 480     # Monte Carlo parameter samples (N_MC); see robustness_checks.py
SEED = 7
NQ = 4

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "font.size": 9,
})

COL = {"product": "#3b7dd8", "tfim": "#d97706", "hea": "#b02e5a"}
LBL = {"product": r"product, $\dim\mathfrak{g}=n$",
       "tfim": r"TFIM chain, $\dim\mathfrak{g}=O(n^2)$",
       "hea": r"hardware-efficient, $\dim\mathfrak{g}=4^n-1$"}


def sweep(family, n, layer_grid, measurement="computational"):
    rows = []
    for L in layer_grid:
        a = FAMILIES[family](n, L)
        r = evaluate(a, n_theta=N_THETA, seed=SEED, measurement=measurement)
        d_of_N = {}
        for N in N_GRID:
            try:
                d_of_N[N] = effective_dimension(r["_fc"], N, GAMMA, p=r["p"])
            except ValueError:
                d_of_N[N] = float("nan")
        se_1000 = effective_dimension_bootstrap_se(r["_fc"], 1000, GAMMA,
                                                   p=r["p"], seed=SEED)
        rows.append({"family": family, "n": n, "L": L, "p": r["p"],
                     "n_mc": N_THETA, "d_N1000_bootstrap_se": se_1000,
                     "dim_g": r["dim_g"], "dim_orbit": r["dim_orbit"],
                     "rank_FQ": r["rank_FQ"], "rank_FC": r["rank_FC"],
                     "stable_rank_FC": r["stable_rank_FC"],
                     "entropy_rank_FC": r["entropy_rank_FC"],
                     "d_N": d_of_N})
        print(f"  {family:<8} L={L:>2} p={r['p']:>3} dim_g={r['dim_g']:>4} "
              f"dim_O={r['dim_orbit']:>3} rkFQ={r['rank_FQ']:>3} "
              f"rkFC={r['rank_FC']:>3} srFC={r['stable_rank_FC']:>5.2f} "
              f"erFC={r['entropy_rank_FC']:>5.2f} d(1e3)={d_of_N[1000]:>6.2f}"
              f" +/- {se_1000:.2f}")
    return rows


def _plot_only_data_path():
    """
    Data file for --plot-only.  Priority:
      1. --data PATH, if given;
      2. ./figure4_data.json, i.e. the output of a full run in this directory;
      3. results/figure4_data.json next to this script (the archived data used
         in the manuscript), so the command also works in a fresh clone.
    """
    if "--data" in sys.argv:
        i = sys.argv.index("--data")
        if i + 1 >= len(sys.argv):
            sys.exit("--data needs a path, e.g. --data results/figure4_data.json")
        path = sys.argv[i + 1]
        if not os.path.isfile(path):
            sys.exit(f"--data: file not found: {path}")
        return path
    if os.path.isfile("figure4_data.json"):
        return "figure4_data.json"
    archived = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "figure4_data.json")
    if os.path.isfile(archived):
        return archived
    sys.exit("--plot-only: no figure4_data.json in the current directory and "
             "no results/figure4_data.json next to the script. Run "
             "'python make_figure4.py' first, or pass --data PATH.")


def main():
    grid = [1, 2, 3, 4, 6, 8]
    if "--plot-only" in sys.argv:
        # Re-plot from an existing sweep (no recomputation). JSON stores the
        # N keys of d_N as strings; restore them to int.
        data_path = _plot_only_data_path()
        with open(data_path) as fh:
            rows = json.load(fh)
        for r in rows:
            r["d_N"] = {int(k): v for k, v in r["d_N"].items()}
        print(f"Loaded sweep from {data_path} (--plot-only; no recomputation)")
    else:
        rows = []
        print(f"Sweeping ansatz families (n={NQ})...")
        for fam in ("product", "tfim", "hea"):
            rows += sweep(fam, NQ, grid)
        with open("figure4_data.json", "w") as fh:
            json.dump(rows, fh, indent=1)

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.3)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ---------------- (a) hierarchy staircase ----------------
    stages = [r"$\dim\mathfrak{g}$", r"$\dim\mathcal{O}_x$",
              r"rank $F_Q$", r"rank $F_C$", r"$d_{N,\gamma}$"]
    xs = np.arange(len(stages))
    for fam in ("product", "tfim", "hea"):
        r = [q for q in rows if q["family"] == fam and q["L"] == 4][0]
        vals = [r["dim_g"], r["dim_orbit"], r["rank_FQ"], r["rank_FC"],
                r["d_N"][1000]]
        # strict rank hierarchy (first four rungs): solid
        ax_a.plot(xs[:4], vals[:4], "o-", color=COL[fam], lw=1.6, ms=5,
                  label=LBL[fam], mfc="white", mew=1.4)
        # finite-N effective dimension: not a rung, so dashed + filled marker
        ax_a.plot(xs[3:], vals[3:], "--", color=COL[fam], lw=1.0, alpha=0.7)
        ax_a.plot(xs[4:], vals[4:], "D", color=COL[fam], ms=4.5)
    ax_a.axvline(3.5, color="0.45", ls=":", lw=0.9)
    ax_a.text(3.56, 0.97, "not in rank\nhierarchy;\nmay exceed\nrank $F_C$",
              transform=ax_a.get_xaxis_transform(), ha="left", va="top",
              fontsize=5.6, color="0.3", linespacing=1.05)
    ax_a.set_yscale("log")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(stages, fontsize=7.5)
    ax_a.set_ylabel("dimension / rank")
    ax_a.set_title(r"(a) hierarchy at $L=4$, $N=10^3$", fontsize=9, loc="left")
    ax_a.grid(alpha=0.25, lw=0.5)
    ax_a.legend(fontsize=6.4, frameon=False, loc="lower left")

    # ---------------- (b) resolution curves ----------------
    for fam in ("product", "tfim", "hea"):
        r = [q for q in rows if q["family"] == fam and q["L"] == 8][0]
        ax_b.plot(N_GRID, [r["d_N"][N] for N in N_GRID], "-", color=COL[fam],
                  lw=1.7, label=LBL[fam])
        ax_b.axhline(r["rank_FC"], color=COL[fam], ls=":", lw=1.0, alpha=0.8)
    ax_b.set_xscale("log")
    ax_b.set_xlabel(r"sample budget $N$")
    ax_b.set_ylabel(r"$d_{N,\gamma}$")
    ax_b.set_title(r"(b) finite-$N$ resolution, $L=8$", fontsize=9, loc="left")
    ax_b.grid(alpha=0.25, lw=0.5)
    ax_b.text(0.97, 0.95, "dotted: asymptotic Fisher-rank limits\n"
              r"($\mathrm{rank}\,F_C$, approached as $N\to\infty$)",
              transform=ax_b.transAxes,
              ha="right", va="top", fontsize=6.4, color="0.35")
    ax_b.text(1.2e5, 15, " 15 (TFIM, HEA)", fontsize=5.8, va="center",
              ha="left", color="0.35", clip_on=False)
    ax_b.text(1.2e5, 4, " 4 (product)", fontsize=5.8, va="center",
              ha="left", color="0.35", clip_on=False)

    # ---------------- (c) phase diagram ----------------
    hea = sorted([q for q in rows if q["family"] == "hea"],
                 key=lambda q: q["p"])
    xs_c = np.array([q["p"] / q["dim_orbit"] for q in hea])
    Z = np.array([[q["d_N"][N] / max(q["rank_FC"], 1) for q in hea]
                  for N in N_GRID])
    norm = TwoSlopeNorm(vmin=0.2, vcenter=1.0, vmax=1.9)
    pc = ax_c.pcolormesh(xs_c, N_GRID, Z, shading="gouraud",
                         cmap="RdYlBu_r", norm=norm)
    ax_c.set_yscale("log")
    ax_c.set_xlabel(r"$p\,/\,\dim\mathcal{O}_x$  (overparameterization ratio)")
    ax_c.set_ylabel(r"sample budget $N$")
    ax_c.set_title(r"(c) hardware-efficient family: effective-dimension-to-rank "
                   r"ratio $d_{N,\gamma}/\mathrm{rank}\,F_C$ (interpolated)",
                   fontsize=9, loc="left", pad=12)
    ax_c.axvline(1.0, color="k", ls="--", lw=1.0, alpha=0.7)
    ax_c.text(1.04, 8e4, r"$p=\dim\mathcal{O}_x$", fontsize=6.8, va="top")
    cs = ax_c.contour(xs_c, N_GRID, Z, levels=[1.0], colors="k",
                      linewidths=1.0, linestyles="-")
    ax_c.clabel(cs, fmt={1.0: r"$d=\mathrm{rank}$"}, fontsize=6.5)
    # the discrete configurations from which the surface is interpolated
    XX, YY = np.meshgrid(xs_c, N_GRID)
    ax_c.plot(XX.ravel(), YY.ravel(), "o", ms=1.6, color="k", alpha=0.45,
              mew=0)
    top = ax_c.secondary_xaxis("top")
    top.set_xticks(xs_c)
    top.set_xticklabels([f"$L={q['L']}$" for q in hea], fontsize=6.2)
    top.tick_params(direction="in", length=2.5, pad=1.5, colors="0.3")
    ax_c.text(0.995, 0.02,
              "dots: computed configurations; color interpolated between them.\n"
              "Unit contour = equality of two diagnostics, not a phase transition.",
              transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.8,
              color="0.15", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    cb = fig.colorbar(pc, ax=ax_c, pad=0.015, fraction=0.045)
    cb.set_label(r"$d_{N,\gamma}/\mathrm{rank}\,F_C$", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.savefig("fig4_phase_diagram.pdf", bbox_inches="tight")
    fig.savefig("fig4_phase_diagram.png", dpi=200, bbox_inches="tight")
    print("\nwrote fig4_phase_diagram.pdf / .png"
          + ("" if "--plot-only" in sys.argv else " / figure4_data.json"))

    # ---------------- predictor comparison ----------------
    print("\nPredictors of d_{N,gamma}  (Spearman rho over all 18 configurations;"
          "\n values equal to rel. 1e-8 treated as ties)")
    print(f"{'N':>8}{'rank F_C':>11}{'stable rk':>11}{'entropy rk':>12}"
          f"{'dim O':>9}{'dim g':>9}")
    for N in (500, 5000, 50000):
        d = np.array([r["d_N"][N] for r in rows])
        line = f"{N:>8}"
        for key in ("rank_FC", "stable_rank_FC", "entropy_rank_FC",
                    "dim_orbit", "dim_g"):
            v = np.array([r[key] for r in rows], dtype=float)
            w = {"rank_FC": 11, "stable_rank_FC": 11, "entropy_rank_FC": 12,
                 "dim_orbit": 9, "dim_g": 9}[key]
            line += f"{spearman_tie_aware(v, d):>+{w}.3f}"
        print(line)

    # ---------------- the sharp measurement bound ----------------
    print(f"\nMeasurement bound check:  rank F_C <= |outcomes| - 1 = {2**NQ - 1}")
    for r in rows:
        flag = "<- saturated" if r["rank_FC"] == 2**NQ - 1 else ""
        print(f"  {r['family']:<8} L={r['L']:>2}  rank F_C={r['rank_FC']:>3}  {flag}")


if __name__ == "__main__":
    main()
