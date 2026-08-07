"""Publication-oriented FES plotting (headless Agg backend).

Only 2-D FES surfaces are plotted; higher-dimensional surfaces are skipped with a message.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .fes import FESGrid  # noqa: E402
from .path.pathways import Pathway, SaddleRecord  # noqa: E402


def _fes_grid_z(grid: FESGrid):
    """Reshape a regular 2-D FES onto (xs, ys, z) arrays for contouring."""
    xs = np.unique(grid.coords[:, 0])
    ys = np.unique(grid.coords[:, 1])
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    z = np.full((len(xs), len(ys)), np.nan)
    for (x, y), e in zip(grid.coords, grid.energy, strict=True):
        z[xi[x], yi[y]] = e
    return xs, ys, z


def plot_fes_with_saddles(
    grid: FESGrid,
    records: list[SaddleRecord],
    out_path: str | os.PathLike[str],
    *,
    title: str = "FES with saddle points",
    levels: int = 30,
) -> Path | None:
    """Filled contour of a 2-D FES with saddle/barrier/POI markers overlaid.

    Returns the written path, or None if the FES is not 2-D.
    """
    if grid.ndim != 2:
        print(f"plot_fes_with_saddles: FES is {grid.ndim}-D; skipping contour plot.")
        return None

    xs, ys, z = _fes_grid_z(grid)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    cf = ax.contourf(xs, ys, z.T, levels=levels, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="free energy")

    styles = {
        "saddle": dict(marker="X", color="red", label="saddle/TS", s=90),
        "barrier": dict(marker="s", color="magenta", label="barrier/saddle", s=60),
        "min": dict(marker="o", color="white", label="minimum", s=55),
        "max": dict(marker="v", color="yellow", label="maximum", s=60),
        "poi": dict(marker="^", color="orange", label="POI", s=70),
    }
    seen = set()
    for r in records:
        st = styles.get(r.type, styles["poi"])
        lbl = st["label"] if r.type not in seen else None
        seen.add(r.type)
        ax.scatter(
            r.cv[0],
            r.cv[1],
            marker=st["marker"],
            c=st["color"],
            s=st["s"],
            edgecolors="black",
            linewidths=0.6,
            label=lbl,
            zorder=5,
        )
        # Label each point so it is recognizable. Minima/barriers show their cluster_id
        # (the number you type into `waypoints: {min_id: N}`); maxima/POIs show their id.
        txt = (
            str(r.cluster_id)
            if (r.type in ("min", "barrier") and r.cluster_id is not None)
            else r.id
        )
        ax.annotate(
            txt,
            (r.cv[0], r.cv[1]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            fontweight="bold",
            color="black",
            zorder=6,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        )
    ax.set_xlabel(grid.cv_names[0])
    ax.set_ylabel(grid.cv_names[1])
    ax.set_title(title)
    if seen:
        ax.legend(loc="best", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def plot_pathway_on_fes(
    grid: FESGrid,
    pathway: Pathway,
    out_path: str | os.PathLike[str],
    *,
    title: str = "Reaction pathway on FES",
    levels: int = 30,
) -> Path | None:
    """Draw the chained reaction path (line + numbered waypoints + saddles) on the FES heatmap."""
    if grid.ndim != 2:
        print(f"plot_pathway_on_fes: FES is {grid.ndim}-D; skipping.")
        return None
    xs, ys, z = _fes_grid_z(grid)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cf = ax.contourf(xs, ys, z.T, levels=levels, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="free energy (eV)")

    ax.plot(pathway.cv[:, 0], pathway.cv[:, 1], "-", color="white", lw=2.0, zorder=4)
    ax.plot(pathway.cv[:, 0], pathway.cv[:, 1], "-", color="black", lw=0.8, zorder=4.1)

    saddles = [r for r in pathway.records if r.type == "saddle"]
    if saddles:
        sx = [r.cv[0] for r in saddles]
        sy = [r.cv[1] for r in saddles]
        ax.scatter(
            sx,
            sy,
            marker="X",
            c="red",
            s=90,
            edgecolors="black",
            linewidths=0.6,
            label="saddle/TS",
            zorder=6,
        )
    for i, wp in enumerate(pathway.waypoints):
        ax.scatter(
            wp.cv[0],
            wp.cv[1],
            marker="o",
            c="white",
            s=70,
            edgecolors="black",
            linewidths=1.0,
            zorder=6,
            label="waypoint" if i == 0 else None,
        )
        ax.annotate(
            str(i),
            (wp.cv[0], wp.cv[1]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
            fontweight="bold",
            color="black",
            zorder=7,
        )
    ax.set_xlabel(grid.cv_names[0])
    ax.set_ylabel(grid.cv_names[1])
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, framealpha=0.8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def plot_reaction_profile(
    pathway: Pathway,
    out_path: str | os.PathLike[str],
    *,
    title: str = "Reaction-coordinate energy profile",
    energy_label: str = "free energy (eV)",
) -> Path:
    """Plot energy vs reaction coordinate, marking saddles (maxima) and waypoint minima.

    Each saddle is annotated with its forward barrier ΔE‡ = E_saddle − (lowest energy on the path
    since the previous saddle / start), i.e. the uphill climb required to reach it.
    """
    rc = pathway.reaction_coord
    e = pathway.energy
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(rc, e, "-", color="#1f77b4", lw=1.5, zorder=2)

    # Waypoint minima: nearest path index to each waypoint's grid point.
    wp_positions = []
    for wp in pathway.waypoints:
        idx = int(np.argmin(np.abs(pathway.grid_indices - wp.grid_index)))
        wp_positions.append((rc[idx], e[idx]))
    if wp_positions:
        wx, wy = zip(*wp_positions, strict=True)
        ax.scatter(wx, wy, marker="o", color="black", s=45, zorder=4, label="waypoint")
        for i, (x, y) in enumerate(wp_positions):
            ax.annotate(
                str(i),
                (x, y),
                textcoords="offset points",
                xytext=(0, -14),
                fontsize=9,
                fontweight="bold",
                ha="center",
            )

    # Saddles: nearest path index to each saddle record.  The forward barrier height is the
    # uphill climb to the saddle = E_saddle - min(energy since the previous saddle / path start).
    saddles = [r for r in pathway.records if r.type == "saddle"]
    saddle_idx = sorted(
        int(np.argmin(np.abs(pathway.grid_indices - r.source_grid_index))) for r in saddles
    )
    prev_pos = 0
    for idx in saddle_idx:
        x, y = rc[idx], e[idx]
        ax.scatter([x], [y], marker="X", color="red", s=80, zorder=5)
        basin_min = float(
            np.min(e[prev_pos : idx + 1])
        )  # lowest point on the way up to this saddle
        dE = y - basin_min
        ax.annotate(
            f"ΔE‡={dE:.3f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            fontsize=8,
            ha="center",
            color="red",
        )
        prev_pos = idx
    ax.scatter([], [], marker="X", color="red", s=80, label="saddle/TS")
    ax.set_xlabel("reaction coordinate (CV arc length)")
    ax.set_ylabel(energy_label)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)
