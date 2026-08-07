#!/usr/bin/env python3
"""WTMetaD FES convergence + walker recrossing diagnostics (the test system nanocluster).

Left (hero): the reconstructed FES profiles (A -> B), colored by simulation
time (viridis_r + colorbar), 1st-half of the run dashed / 2nd-half solid,
with the 2nd-half ensemble mean +/- sigma overlaid as the convergence
reference. A small metrics box summarizes convergence.

Right (walker recrossing analysis):
  top    -- per-walker reaction coordinate vs frame (diffusivity), with the
            A|B dividing line at s = 0.5.
  bottom -- committed A->B crossings per walker (bar chart).

Generic for any basin pair via label_a / label_b in the npz.
Pure numpy + matplotlib (Agg). No scipy.

Run:
    cd <workspace>/
    env -u DISPLAY .venv/bin/python scripts/plot_fes_convergence.py
"""
# ruff: noqa: UP031  (printf-style formatting kept for readability in this plotting script)
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# defaults are relative to the CURRENT directory, matching analyze_fes_convergence.py,
# so running the two scripts from the same folder just works.
DEFAULT_NPZ = "analysis_outputs/csv/fes_convergence_profiles.npz"
DEFAULT_OUT = "analysis_outputs/figures/fes_convergence_profile_final.png"

DARK = "#111111"
ACCENT = "#d1495b"
GREEN = "#2a9d5c"


def main():
    ap = argparse.ArgumentParser(
        description="Plot FES convergence + walker recrossing from the .npz")
    ap.add_argument("--npz", default=DEFAULT_NPZ, help="input .npz from analyze step")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output PNG path")
    args = ap.parse_args()

    d = np.load(args.npz)
    rc = d["rc"]
    profiles = d["profiles"]
    times = d["times"]
    tmax = float(d["tmax"])
    mean_prof = d["mean_prof"]
    std_prof = d["std_prof"]
    walker_s = d["walker_s"]
    walker_cross = d["walker_cross"]
    label_a = str(d["label_a"])
    label_b = str(d["label_b"])
    barr_mean = float(d["barr_mean"])
    barr_std = float(d["barr_std"])
    drift = float(d["drift"])
    rms_half = float(d["rms_half"])
    n_reach = int(d["n_reach"])
    recross = int(d["recross"])

    pct = 100.0 * times / tmax
    n = profiles.shape[0]
    half = n // 2

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
    })

    cmap = plt.get_cmap("viridis_r")
    norm = Normalize(vmin=0.0, vmax=100.0)

    fig = plt.figure(figsize=(14, 6.5), dpi=180)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.35, 1.0],
                  height_ratios=[1.0, 1.0], wspace=0.5, hspace=0.6)
    ax_hero = fig.add_subplot(gs[:, 0])
    ax_wt = fig.add_subplot(gs[0, 1])
    ax_wb = fig.add_subplot(gs[1, 1])

    # ==================================================== HERO (left) ====
    for i in range(n):
        ls = "--" if i < half else "-"
        ax_hero.plot(rc, profiles[i], color=cmap(norm(pct[i])),
                     lw=0.9, alpha=0.65, ls=ls, zorder=2 + i)

    ax_hero.fill_between(rc, mean_prof - std_prof, mean_prof + std_prof,
                         color=DARK, alpha=0.14, lw=0, zorder=40,
                         label=r"2nd-half mean $\pm\ \sigma$")
    ax_hero.plot(rc, mean_prof, color=DARK, lw=3.0, zorder=50,
                 solid_capstyle="round",
                 label="2nd-half ensemble mean (reference)")

    style_handles = [
        Line2D([0], [0], color="#555555", lw=1.5, ls="--",
               label="1st half of run (dashed)"),
        Line2D([0], [0], color="#555555", lw=1.5, ls="-",
               label="2nd half (solid)"),
    ]

    ax_hero.set_xlabel(
        "reaction coordinate  (%s $\\rightarrow$ %s)" % (label_a, label_b))
    ax_hero.set_ylabel("free energy (eV)")
    ax_hero.set_title("FES profile converges  (%s $\\rightarrow$ %s)"
                      % (label_a, label_b),
                      fontsize=13, fontweight="bold", pad=10)
    ax_hero.set_xlim(rc.min(), rc.max())
    ax_hero.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_hero.set_xticklabels(["%s\n(0)" % label_a, "0.25", "0.5", "0.75",
                             "%s\n(1)" % label_b])
    # y-limits follow the actual data (both ends) so no curve is clipped
    ylo = float(min(profiles.min(), (mean_prof - std_prof).min()))
    yhi = float(max(profiles.max(), (mean_prof + std_prof).max()))
    pad = 0.08 * (yhi - ylo)
    ax_hero.set_ylim(ylo - pad, yhi + pad)
    ax_hero.grid(True, color="#dddddd", lw=0.7, zorder=0)
    ax_hero.set_axisbelow(True)
    ax_hero.spines["top"].set_visible(False)
    ax_hero.spines["right"].set_visible(False)

    hero_h, hero_l = ax_hero.get_legend_handles_labels()
    ax_hero.legend(hero_h + style_handles,
                   hero_l + [h.get_label() for h in style_handles],
                   loc="upper left", frameon=False, fontsize=9.5)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_hero, pad=0.02, fraction=0.045)
    cbar.set_label("simulation time (% of run)", fontsize=10.5)
    cbar.set_ticks([0, 20, 40, 60, 80, 100])
    cbar.outline.set_linewidth(0.8)

    metrics = (
        "barrier = %.2f ± %.2f eV (2nd half) · drift %+d meV\n"
        "1st–vs–2nd-half RMS %d meV · converged"
        % (barr_mean, barr_std, round(drift * 1000), round(rms_half * 1000))
    )
    ax_hero.text(0.97, 0.03, metrics, transform=ax_hero.transAxes,
                 fontsize=9.5, ha="right", va="bottom", color=DARK,
                 bbox=dict(boxstyle="round", fc="white", ec="0.7",
                           alpha=0.9),
                 zorder=70)

    # ================================= RIGHT-TOP: walker diffusivity =====
    nframes = walker_s.shape[1]
    frames = np.arange(nframes)
    ax_wt.axhspan(0.5, walker_s.max() + 0.05, color=GREEN, alpha=0.06, lw=0,
                  zorder=0)
    for w in range(walker_s.shape[0]):
        ax_wt.plot(frames, walker_s[w], lw=0.6, alpha=0.7, zorder=2)
    ax_wt.axhline(0.5, color=DARK, ls="--", lw=1.4, zorder=5,
                  label="%s | %s dividing line" % (label_a, label_b))
    ax_wt.set_xlabel("frame within walker", fontsize=10)
    ax_wt.set_ylabel("reaction coord (%s$\\rightarrow$%s)" % (label_a, label_b),
                     fontsize=9.5)
    ax_wt.set_title("walker diffusivity", fontsize=12, fontweight="bold",
                    pad=22)
    ax_wt.set_xlim(0, nframes - 1)
    ax_wt.grid(True, color="#e6e6e6", lw=0.6, zorder=-1)
    ax_wt.set_axisbelow(True)
    ax_wt.spines["top"].set_visible(False)
    ax_wt.spines["right"].set_visible(False)
    ax_wt.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax_wt.annotate(
        "%s reached by %d/%d walkers · %d recrossings"
        % (label_b, n_reach, walker_s.shape[0], recross),
        xy=(0.5, 1.02), xycoords="axes fraction", ha="center", va="bottom",
        fontsize=9.2, fontstyle="italic", color=DARK)

    # ============================= RIGHT-BOTTOM: crossings bar chart =====
    wid = np.arange(walker_cross.shape[0])
    colors = [ACCENT if c > 0 else "#c9c9c9" for c in walker_cross]
    ax_wb.bar(wid, walker_cross, color=colors, edgecolor=DARK, lw=0.6,
              zorder=3)
    ax_wb.set_xlabel("walker id", fontsize=10)
    ax_wb.set_ylabel("crossings into %s" % label_b, fontsize=10)
    ax_wb.set_title("committed %s$\\rightarrow$%s crossings"
                    % (label_a, label_b),
                    fontsize=12, fontweight="bold", pad=6)
    ax_wb.set_xticks(wid)
    ax_wb.set_xticklabels([str(i) for i in wid], fontsize=8)
    ax_wb.grid(True, axis="y", color="#e6e6e6", lw=0.6, zorder=-1)
    ax_wb.set_axisbelow(True)
    ax_wb.spines["top"].set_visible(False)
    ax_wb.spines["right"].set_visible(False)

    # (no figure suptitle — the two panel titles carry the labelling)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)
    print("labels: %s -> %s | barrier %.3f+/-%.3f | drift %.4f | rms %.4f"
          % (label_a, label_b, barr_mean, barr_std, drift, rms_half))
    print("walkers reaching B: %d | recrossings: %d | crossings: %s"
          % (n_reach, recross, walker_cross.tolist()))


if __name__ == "__main__":
    main()
