#!/usr/bin/env python3
"""Stage A CLI — extract saddle points / barriers / POIs from a reconstructed FES.

Reads a YAML config (see config/stage_a.example.yaml), builds the MEPSAnd network headlessly,
extracts saddle points along the minimum-energy path between two basins (plus optional global
barriers and arbitrary points of interest), and writes a tidy CSV + provenance sidecar + an
optional FES figure.  Deterministic; supports --dry-run.
"""

from __future__ import annotations

import argparse
import sys

from _bootstrap import ensure_fes2xyz_importable

ensure_fes2xyz_importable()

import numpy as np  # noqa: E402

from fes2xyz import __version__  # noqa: E402
from fes2xyz.fes import FESNetwork, load_fes  # noqa: E402
from fes2xyz.path.pathways import (  # noqa: E402
    extract_all_barriers,
    extract_all_maxima,
    extract_all_minima,
    extract_mep_saddles,
    resolve_pois,
    to_tidy_csv,
)
from fes2xyz.utils import config_hash, load_config, set_seed, write_provenance  # noqa: E402


def _resolve_basin(net: FESNetwork, spec: dict) -> int:
    if "min_id" in spec:
        return net.select_basin(min_id=int(spec["min_id"]))
    if "cv_point" in spec:
        return net.select_basin(cv_point=spec["cv_point"])
    if "cv_box" in spec:
        return net.select_basin(cv_box=np.asarray(spec["cv_box"], dtype=float))
    raise ValueError(f"basin spec must have min_id / cv_point / cv_box; got {spec}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-c", "--config", required=True, help="Path to Stage A YAML config.")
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
    out_cfg = cfg.get("output", {})

    grid = load_fes(
        fes_cfg["path"],
        cv_names=fes_cfg.get("cv_names"),
        has_error_column=bool(fes_cfg.get("has_error_column", False)),
        energy_offset=fes_cfg.get("energy_offset", "min"),
        coarsen=int(fes_cfg.get("coarsen", 1)),
    )
    periodicity = net_cfg.get("periodicity")

    if args.dry_run:
        print(f"[dry-run] fes2xyz {__version__}")
        print(
            f"[dry-run] FES: {grid.source_path} ({grid.n_points} pts, {grid.ndim}-D, "
            f"CVs={grid.cv_names}, sha256={grid.source_sha256[:12]}...)"
        )
        print(
            f"[dry-run] network: diagonals={net_cfg.get('diagonals', False)} "
            f"assume_grid={net_cfg.get('assume_grid', True)} periodicity={periodicity}"
        )
        b = cfg.get("basins", {})
        basin_desc = (
            "auto (two deepest minima)"
            if (b.get("auto") or not {"origin", "target"} <= set(b))
            else f"origin={b.get('origin')} target={b.get('target')}"
        )
        print(f"[dry-run] basins: {basin_desc}")
        print(
            f"[dry-run] paths: n_alt={cfg.get('paths', {}).get('n_alt_paths', 0)} "
            f"all_minima={cfg.get('extras', {}).get('all_minima', False)} "
            f"all_barriers={cfg.get('extras', {}).get('all_barriers', False)} "
            f"all_maxima={cfg.get('extras', {}).get('all_maxima', False)} "
            f"n_pois={len(cfg.get('extras', {}).get('pois', []))}"
        )
        print(f"[dry-run] would write CSV -> {out_cfg.get('csv')}")
        if out_cfg.get("figure"):
            print(f"[dry-run] would write figure -> {out_cfg.get('figure')}")
        return 0

    net = FESNetwork(
        grid,
        diagonals=bool(net_cfg.get("diagonals", False)),
        assume_grid=bool(net_cfg.get("assume_grid", True)),
        periodicity=tuple(periodicity) if periodicity is not None else None,
    )

    basins_cfg = cfg.get("basins", {})
    paths_cfg = cfg.get("paths", {})
    inventory_only = bool(basins_cfg.get("inventory_only", False))

    records = []
    origin = target = None
    if basins_cfg.get("auto") or not {"origin", "target"} <= set(basins_cfg):
        # Auto: MEP between the two deepest minima.
        mins = net.minima().sort_values("energy").reset_index(drop=True)
        if len(mins) < 2:
            print(f"Only {len(mins)} minimum found; no MEP to extract.")
            inventory_only = True
        else:
            origin = int(mins.loc[0, "cluster_id"])
            target = int(mins.loc[1, "cluster_id"])
            print(
                f"Auto basins: origin=min {origin} (E={mins.loc[0, 'energy']:.4f}), "
                f"target=min {target} (E={mins.loc[1, 'energy']:.4f})"
            )
    else:
        origin = _resolve_basin(net, basins_cfg["origin"])
        target = _resolve_basin(net, basins_cfg["target"])

    if not inventory_only:
        records = extract_mep_saddles(
            net,
            origin,
            target,
            n_alt_paths=int(paths_cfg.get("n_alt_paths", 0)),
            include_minima=bool(paths_cfg.get("include_minima", False)),
        )

    extras = cfg.get("extras", {})
    if extras.get("all_minima", False):
        records += extract_all_minima(net)
    if extras.get("all_barriers", False):
        records += extract_all_barriers(net)
    if extras.get("all_maxima", False):
        records += extract_all_maxima(net)
    if extras.get("pois"):
        records += resolve_pois(net, extras["pois"])

    csv_path = out_cfg["csv"]
    to_tidy_csv(records, csv_path, grid.cv_names)
    write_provenance(
        csv_path,
        {
            "tool": "extract_saddles",
            "fes2xyz_version": __version__,
            "config": cfg,
            "config_hash": config_hash(cfg),
            "seed": int(cfg.get("seed", 0)),
            "sources": {"fes": {"path": str(grid.source_path), "sha256": grid.source_sha256}},
            "resolved": {
                "origin_min_id": origin,
                "target_min_id": target,
                "energy_shift": grid.energy_shift,
                "n_records": len(records),
            },
        },
    )
    print(f"Wrote {len(records)} records -> {csv_path}")

    fig_path = out_cfg.get("figure")
    if fig_path:
        from fes2xyz.plotting import plot_fes_with_saddles

        written = plot_fes_with_saddles(grid, records, fig_path)
        if written:
            print(f"Wrote figure -> {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
