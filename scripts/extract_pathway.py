#!/usr/bin/env python3
"""Stage-A (pathway) CLI — build a reaction pathway through chosen waypoints.

Reads a YAML config (see config/pathway.example.yaml): an FES + an ordered list of waypoints
(minimum ids, or CV points that snap to the nearest minimum / an arbitrary grid node), or a
`waypoints_file` produced by scripts/pick_waypoints.py.  Builds the chained minimum-energy path,
writes the records CSV (waypoints + saddles, feeds extract_structures.py), the full reaction-
coordinate profile CSV, and two figures: the path on the FES heatmap and the energy-vs-reaction-
coordinate profile.  Prints the minima inventory so ids can be chosen.  Deterministic; --dry-run.
"""

from __future__ import annotations

import argparse
import sys

from _bootstrap import ensure_fes2xyz_importable

ensure_fes2xyz_importable()

import yaml  # noqa: E402

from fes2xyz import __version__  # noqa: E402
from fes2xyz.fes import FESNetwork, load_fes  # noqa: E402
from fes2xyz.path.pathways import build_pathway, pathway_profile_to_csv, to_tidy_csv  # noqa: E402
from fes2xyz.utils import config_hash, load_config, set_seed, write_provenance  # noqa: E402


def _load_waypoints(cfg_pathway: dict) -> list[dict]:
    """Waypoints come from an inline `waypoints` list or a `waypoints_file` (YAML with `waypoints`)."""
    if cfg_pathway.get("waypoints_file"):
        with open(cfg_pathway["waypoints_file"]) as fh:
            wp_doc = yaml.safe_load(fh)
        wps = wp_doc["waypoints"] if isinstance(wp_doc, dict) else wp_doc
    else:
        wps = cfg_pathway.get("waypoints")
    if not wps or len(wps) < 2:
        raise ValueError("pathway needs >= 2 waypoints (inline 'waypoints' or 'waypoints_file').")
    return list(wps)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-c", "--config", required=True, help="Path to pathway YAML config.")
    p.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print the plan; write nothing."
    )
    p.add_argument("--version", action="version", version=f"fes2xyz {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 0)))

    fes_cfg = cfg["fes"]
    net_cfg = cfg.get("network", {})
    pw_cfg = cfg.get("pathway", {})
    out_cfg = cfg.get("output", {})

    grid = load_fes(
        fes_cfg["path"],
        cv_names=fes_cfg.get("cv_names"),
        has_error_column=bool(fes_cfg.get("has_error_column", False)),
        energy_offset=fes_cfg.get("energy_offset", "min"),
        coarsen=int(fes_cfg.get("coarsen", 1)),
    )
    waypoints = _load_waypoints(pw_cfg)
    periodicity = net_cfg.get("periodicity")

    if args.dry_run:
        print(f"[dry-run] fes2xyz {__version__}")
        print(
            f"[dry-run] FES: {grid.source_path} ({grid.n_points} pts, {grid.ndim}-D, CVs={grid.cv_names})"
        )
        print(f"[dry-run] waypoints ({len(waypoints)}): {waypoints}")
        print(f"[dry-run] reaction_coord sigma={pw_cfg.get('sigma')}")
        print(f"[dry-run] would write records -> {out_cfg.get('records_csv')}")
        print(f"[dry-run] would write profile -> {out_cfg.get('profile_csv')}")
        print(
            f"[dry-run] would write figures -> {out_cfg.get('fes_figure')}, {out_cfg.get('profile_figure')}"
        )
        return 0

    net = FESNetwork(
        grid,
        diagonals=bool(net_cfg.get("diagonals", False)),
        assume_grid=bool(net_cfg.get("assume_grid", True)),
        periodicity=tuple(periodicity) if periodicity is not None else None,
    )

    # Print the minima inventory so the user can choose ids for the config.
    minima = net.minima().sort_values("energy").reset_index(drop=True)
    print("Minima inventory (cluster_id, CVs, energy):")
    print(minima.to_string(index=False))

    pathway = build_pathway(net, waypoints, sigma=pw_cfg.get("sigma"))
    n_saddles = sum(1 for r in pathway.records if r.type == "saddle")
    print(
        f"\nPathway: {len(pathway.waypoints)} waypoints, {n_saddles} saddle(s), "
        f"{pathway.grid_indices.shape[0]} path points, "
        f"length={pathway.reaction_coord[-1]:.4f} (CV arc)."
    )

    records_csv = out_cfg["records_csv"]
    to_tidy_csv(pathway.records, records_csv, grid.cv_names)
    if out_cfg.get("profile_csv"):
        pathway_profile_to_csv(pathway, out_cfg["profile_csv"])

    if out_cfg.get("fes_figure") or out_cfg.get("profile_figure"):
        from fes2xyz.plotting import plot_pathway_on_fes, plot_reaction_profile

        if out_cfg.get("fes_figure"):
            w = plot_pathway_on_fes(grid, pathway, out_cfg["fes_figure"])
            if w:
                print(f"Wrote FES+path figure -> {w}")
        if out_cfg.get("profile_figure"):
            w = plot_reaction_profile(pathway, out_cfg["profile_figure"])
            print(f"Wrote reaction-profile figure -> {w}")

    write_provenance(
        records_csv,
        {
            "tool": "extract_pathway",
            "fes2xyz_version": __version__,
            "config": cfg,
            "config_hash": config_hash(cfg),
            "seed": int(cfg.get("seed", 0)),
            "sources": {"fes": {"path": str(grid.source_path), "sha256": grid.source_sha256}},
            "resolved": {
                "waypoints": [
                    {
                        "label": w.label,
                        "grid_index": w.grid_index,
                        "kind": w.kind,
                        "cluster_id": w.cluster_id,
                        "cv": list(w.cv),
                        "energy": w.energy,
                    }
                    for w in pathway.waypoints
                ],
                "n_saddles": n_saddles,
                "path_length": float(pathway.reaction_coord[-1]),
                "energy_shift": grid.energy_shift,
            },
        },
    )
    print(f"Wrote {len(pathway.records)} records -> {records_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
