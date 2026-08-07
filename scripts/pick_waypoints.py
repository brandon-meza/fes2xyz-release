#!/usr/bin/env python3
"""Interactive waypoint picker — click the FES heatmap to choose a pathway, save to YAML.

Click points in order on the FES heatmap; each click snaps to the nearest detected minimum by
default (press ``f`` to toggle free/arbitrary points, ``m`` to go back to minima-snap; ``u`` undoes
the last point; ``w`` writes and closes).  The result is a ``waypoints.yaml`` that
``scripts/extract_pathway.py`` consumes for a reproducible re-run.

This is a thin GUI wrapper: it needs a display (uses the TkAgg backend) and only reads the FES grid
plus a minima-inventory CSV (from a prior ``extract_pathway``/``extract_saddles`` run).  It never
imports ``fes2xyz.plotting`` or constructs a ``FESNetwork`` (both would force the Agg backend), so the
interactive backend stays available.  The snap-and-serialize logic lives in ``snap_waypoint`` /
``waypoints_to_yaml`` so it is unit-testable without a display.
"""

from __future__ import annotations

import argparse
import sys

from _bootstrap import ensure_fes2xyz_importable

ensure_fes2xyz_importable()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from fes2xyz.fes import load_fes  # noqa: E402  (load_fes does NOT import MEPSAnd)


def snap_waypoint(
    click_xy, minima_df: pd.DataFrame, cv_names, *, snap_to_minimum: bool = True
) -> dict:
    """Turn a click (x, y) into a waypoint spec.

    ``snap_to_minimum``: return ``{min_id: <nearest minimum cluster_id>}``; otherwise
    ``{cv_point: [x, y], snap: false}`` (an arbitrary point).  ``minima_df`` must have the CV-name
    columns plus ``cluster_id``.
    """
    if snap_to_minimum:
        pts = minima_df[list(cv_names)].to_numpy(dtype=float)
        d = np.linalg.norm(pts - np.asarray(click_xy, dtype=float)[None, :], axis=1)
        cid = int(minima_df.iloc[int(np.argmin(d))]["cluster_id"])
        return {"min_id": cid}
    return {"cv_point": [float(click_xy[0]), float(click_xy[1])], "snap": False}


def waypoints_to_yaml(waypoints: list[dict], path) -> None:
    """Write the ordered waypoint specs to a YAML file (``{waypoints: [...]}``)."""
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump({"waypoints": waypoints}, fh, sort_keys=False)


def _load_minima(minima_csv: str, cv_names) -> pd.DataFrame:
    df = pd.read_csv(minima_csv)
    if "type" in df.columns:
        df = df[df["type"].isin(["min", "minimum"])]
    needed = [*cv_names, "cluster_id"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"{minima_csv}: needs columns {needed}; missing {missing} (has {list(df.columns)})"
        )
    return df.reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--fes", required=True, help="FES grid file (CV1 CV2 energy).")
    p.add_argument("--cv-names", nargs=2, required=True, metavar=("CV1", "CV2"))
    p.add_argument(
        "--minima", required=True, help="CSV inventory with the CV columns + cluster_id."
    )
    p.add_argument(
        "--out", default="analysis_outputs/waypoints.yaml", help="Output waypoints YAML."
    )
    p.add_argument("--has-error-column", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - interactive GUI
    args = build_parser().parse_args(argv)
    cv_names = tuple(args.cv_names)

    import matplotlib

    matplotlib.use("TkAgg")  # must precede pyplot import; no fes2xyz.plotting import anywhere here
    import matplotlib.pyplot as plt

    grid = load_fes(args.fes, cv_names=cv_names, has_error_column=args.has_error_column)
    minima = _load_minima(args.minima, cv_names)

    xs = np.unique(grid.coords[:, 0])
    ys = np.unique(grid.coords[:, 1])
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    z = np.full((len(xs), len(ys)), np.nan)
    for (x, y), e in zip(grid.coords, grid.energy, strict=True):
        z[xi[x], yi[y]] = e

    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(xs, ys, z.T, levels=30, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="free energy (eV)")
    ax.scatter(
        minima[cv_names[0]],
        minima[cv_names[1]],
        marker="o",
        c="white",
        edgecolors="black",
        s=40,
        zorder=5,
    )
    for _, row in minima.iterrows():
        ax.annotate(
            str(int(row["cluster_id"])),
            (row[cv_names[0]], row[cv_names[1]]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="white",
        )
    ax.set_xlabel(cv_names[0])
    ax.set_ylabel(cv_names[1])

    state = {"snap": True, "waypoints": [], "artists": []}

    def title():
        mode = "MINIMA-snap" if state["snap"] else "FREE points"
        ax.set_title(
            f"[{mode}] click to add · f/m toggle · u undo · w write&close "
            f"({len(state['waypoints'])} picked)"
        )
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None:
            return
        spec = snap_waypoint(
            (event.xdata, event.ydata), minima, cv_names, snap_to_minimum=state["snap"]
        )
        if "min_id" in spec:
            row = minima[minima["cluster_id"] == spec["min_id"]].iloc[0]
            x, y = row[cv_names[0]], row[cv_names[1]]
        else:
            x, y = spec["cv_point"]
        state["waypoints"].append(spec)
        state["artists"].append(ax.plot(x, y, marker="*", color="red", ms=14, zorder=8)[0])
        title()

    def on_key(event):
        if event.key == "f":
            state["snap"] = False
            title()
        elif event.key == "m":
            state["snap"] = True
            title()
        elif event.key == "u" and state["waypoints"]:
            state["waypoints"].pop()
            state["artists"].pop().remove()
            title()
        elif event.key == "w":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    title()
    plt.show()

    if len(state["waypoints"]) < 2:
        print(f"Only {len(state['waypoints'])} waypoint(s) picked; need >= 2. Not writing.")
        return 1
    waypoints_to_yaml(state["waypoints"], args.out)
    print(f"Wrote {len(state['waypoints'])} waypoints -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
