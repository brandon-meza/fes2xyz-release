#!/usr/bin/env python3
"""Two explanatory sketches for the briefing's internal-Q&A appendix.

FIGURE 1  committor_concept.png  (Q11/Q16)
  (a) committor ISOSURFACES on our real 10 K FES -- the object in Mitchell &
      Rotskoff (arXiv:2408.05879) Fig 3a: iso-q lines with q=1/2 marking the true
      dividing surface.  FES is real; the iso-q lines are a schematic sigmoid.
  (b) committor HISTOGRAM, good reaction coordinate -> sharp peak at p_B=0.5.
  (c) committor HISTOGRAM, poor/soft CV -> bimodal at 0 and 1 (what our shots
      look like so far).  These two are the Peters/Bolhuis RC-quality test.

FIGURE 2  entropy_split_concept.png  (Q7/Q17)
  F = <U> - T S along a CV, two scenarios:
  (a) energetic near-degeneracy: <U> already flat -> F flat, T S ~ 0.
  (b) entropic flattening: <U> has structure (wells+barrier) but F is flat
      because the gap T S = <U> - F fills it in -> entropy did the flattening.

All panels are schematics EXCEPT the FES contour in Fig 1a (real, from FES.dat).
Deterministic (analytic curves; no RNG).  House style: Agg, viridis, accent.
Run from repo root:  .venv/bin/python scripts/plot_committor_and_entropy_schematics.py
"""
from __future__ import annotations

from math import gamma
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FES_DAT = REPO / "Gold_55_10K_16_Walkers" / "FES.dat"
FIGDIR = REPO / "analysis_outputs" / "figures"

ACCENT = "#1F4E79"
GOOD = "#1E7D34"
BAD = "#B02418"

MIN0 = np.array([0.931, -3.060])
MIN4 = np.array([1.083, -3.909])
SADDLE = np.array([1.072, -3.747])


def _load_fes():
    d = np.loadtxt(FES_DAT)
    cv1, cv2, f = d[:, 0], d[:, 1], d[:, 2]
    xs, ys = np.unique(cv1), np.unique(cv2)
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    z = np.full((len(ys), len(xs)), np.nan)
    for a, b, e in zip(cv1, cv2, f):
        z[yi[b], xi[a]] = e
    return xs, ys, z - np.nanmin(z)


def _beta_shape(x, a, b):
    """Un-normalised Beta(a,b) density, scaled to max 1 (analytic, deterministic)."""
    y = x ** (a - 1) * (1 - x) ** (b - 1)
    return y / y.max()


# ============================================================ FIGURE 1: committor
def figure_committor():
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # (a) committor isosurfaces on the REAL FES ----------------------------------
    ax = axes[0]
    xs, ys, z = _load_fes()
    ax.contourf(xs, ys, np.clip(z, 0, 0.7), levels=22, cmap="viridis", vmax=0.7)
    X, Y = np.meshgrid(xs, ys)
    a = MIN4 - MIN0
    frac = ((X - MIN0[0]) * a[0] + (Y - MIN0[1]) * a[1]) / (a @ a)
    f_sad = ((SADDLE - MIN0) @ a) / (a @ a)
    q = 1.0 / (1.0 + np.exp(-7.0 * (frac - f_sad)))       # schematic committor
    q = np.where(z < 0.9, q, np.nan)                       # only in sampled region
    cs = ax.contour(xs, ys, q, levels=[0.1, 0.3, 0.5, 0.7, 0.9],
                    colors=["white", "white", BAD, "white", "white"],
                    linewidths=[0.9, 0.9, 2.2, 0.9, 0.9])
    ax.clabel(cs, fmt=lambda v: f"q={v:.1f}", fontsize=7, inline=True)
    for p, name, dx in [(MIN0, "min0", 6), (MIN4, "min4", 6)]:
        ax.plot(*p, "o", mfc="white", mec="black", mew=1.1, ms=8, zorder=6)
        ax.annotate(name, p, textcoords="offset points", xytext=(dx, 5),
                    fontsize=8.5, fontweight="bold", color="white")
    ax.set_xlabel("ln_surf_space", fontsize=9)
    ax.set_ylabel("lnlq6", fontsize=9)
    ax.set_title("(a)  Committor iso-q on the real FES\n(like arXiv:2408.05879 Fig 3a)",
                 fontsize=9.5, color=ACCENT, fontweight="bold")
    ax.text(0.03, 0.03, "FES real; iso-q lines schematic.\nq=0.5 (red) = true dividing surface.",
            transform=ax.transAxes, fontsize=7.2, color="white", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc=ACCENT, ec="none", alpha=0.8))

    # (b) good RC histogram ------------------------------------------------------
    ax = axes[1]
    xc = np.linspace(0.001, 0.999, 40)
    ax.bar(xc, _beta_shape(xc, 7, 7), width=1 / 40, color=GOOD, alpha=0.85,
           edgecolor="black", linewidth=0.3)
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.set_xlabel(r"committor $p_B$", fontsize=9)
    ax.set_ylabel("count (schematic)", fontsize=8.5)
    ax.set_title("(b)  Histogram - GOOD reaction coordinate",
                 fontsize=9.5, color=GOOD, fontweight="bold")
    ax.text(0.5, 0.97, "sharp peak at 0.5\n= shots split 50/50\n= CVs separate the basins",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.6)

    # (c) poor CV histogram ------------------------------------------------------
    ax = axes[2]
    ax.bar(xc, _beta_shape(xc, 0.35, 0.35), width=1 / 40, color=BAD, alpha=0.85,
           edgecolor="black", linewidth=0.3)
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.set_xlabel(r"committor $p_B$", fontsize=9)
    ax.set_title("(c)  Histogram - POOR / soft CV",
                 fontsize=9.5, color=BAD, fontweight="bold")
    ax.text(0.5, 0.97, "piles up at 0 and 1\n= shots already committed\n"
                       "= our shots so far (didn't split)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.6)

    fig.tight_layout()
    out = FIGDIR / "committor_concept.png"
    fig.savefig(out, dpi=200); fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {out}")


# ====================================================== FIGURE 2: entropy split
def _wells(s, depthA, depthB, barrier):
    return (-depthA * np.exp(-((s - 0.28) / 0.09) ** 2)
            - depthB * np.exp(-((s - 0.72) / 0.09) ** 2)
            + barrier * np.exp(-((s - 0.5) / 0.13) ** 2))


def figure_entropy():
    s = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)

    def draw(ax, U, F, title, color, note):
        TS = U - F  # gap between U and F = T S (>= 0)
        ax.fill_between(s, F, U, color=color, alpha=0.18, label=r"$T\,S=\langle U\rangle-F$")
        ax.plot(s, U, "-", color="#444444", lw=2.2, label=r"$\langle U\rangle(s)$ (energy)")
        ax.plot(s, F, "-", color=ACCENT, lw=2.4, label="$F(s)$ (free energy)")
        ax.set_xlabel("collective variable  s", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10, color=color, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.6, framealpha=0.9)
        ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=7.8, va="bottom")

    # (a) energetic near-degeneracy: U already flat -> F flat, TS ~ small const
    Ua = _wells(s, 1.0, 1.0, 0.15) * 0.15 - 1.6            # nearly flat
    Fa = Ua - 0.12                                          # small constant gap
    draw(axes[0], Ua, Fa, "(a)  Energetic near-degeneracy", GOOD,
         r"$\langle U\rangle$ already flat $\Rightarrow$ $F$ flat," "\n"
         r"$T\,S\approx$ small constant. Entropy is NOT the cause.")

    # (b) entropic flattening: U has wells+barrier, F flat -> TS gap fills it in
    Ub = _wells(s, 2.0, 1.0, 1.6) - 0.2
    Fb = np.full_like(s, Ub.min() - 0.15)                  # flat, just below U
    draw(axes[1], Ub, Fb, "(b)  Entropic flattening", BAD,
         r"$\langle U\rangle$ structured but $F$ flat $\Rightarrow$" "\n"
         r"$T\,S=\langle U\rangle-F$ fills the wells/barrier." "\n"
         "Entropy DID the flattening.")
    axes[0].set_ylabel("energy (arb.)", fontsize=9)

    fig.suptitle(r"Splitting $F=\langle U\rangle-T\,S$ by reweighting: reweight $\to$ "
                 r"$F=-k_BT\ln P(s)$;  bin $\langle U\rangle(s)$;  $T\,S=\langle U\rangle-F$",
                 fontsize=9.6, color=ACCENT, y=0.98)
    fig.text(0.5, 0.01, "Schematic. At 10 K the absolute T S is small, so the split "
             "diagnoses configurational (CV-degeneracy) entropy; the finite-T "
             "fluxional entropy needs ~300 K.", ha="center", fontsize=7.4, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.91))
    out = FIGDIR / "entropy_split_concept.png"
    fig.savefig(out, dpi=200); fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    FIGDIR.mkdir(parents=True, exist_ok=True)
    figure_committor()
    figure_entropy()
