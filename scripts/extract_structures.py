#!/usr/bin/env python3
"""Stage B CLI — extract CP2K structures at FES points of interest.

Reads the Stage A saddle CSV plus a per-frame COLVAR and a CP2K ``.xyz`` trajectory (see
config/stage_b.example.yaml), matches each saddle to the nearest sampled frame(s) in CV space,
and copies those exact frames out of the trajectory into per-saddle ``.xyz`` files with a
manifest CSV.  Match quality (CV distance) is reported honestly; unmatched saddles are flagged,
never dropped.  Deterministic; supports --dry-run.
"""

from __future__ import annotations

import argparse
import sys

from _bootstrap import ensure_fes2xyz_importable

ensure_fes2xyz_importable()

import pandas as pd  # noqa: E402

from fes2xyz import __version__  # noqa: E402
from fes2xyz.path.pathways import SaddleRecord  # noqa: E402
from fes2xyz.structure_extraction import (  # noqa: E402
    extract_structures,
    load_colvar,
    match_frames,
    write_manifest,
)
from fes2xyz.utils import config_hash, load_config, set_seed, write_provenance  # noqa: E402


def _records_from_csv(csv_path: str, cv_names: list[str]) -> list[SaddleRecord]:
    df = pd.read_csv(csv_path)
    missing = [c for c in cv_names if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing CV columns {missing}; present: {list(df.columns)}")
    records = []
    for _, row in df.iterrows():
        records.append(
            SaddleRecord(
                id=str(row["id"]),
                type=str(row.get("type", "poi")),
                cv=tuple(float(row[c]) for c in cv_names),
                energy=float(row["energy"]) if "energy" in df.columns else float("nan"),
                source_grid_index=int(row["source_grid_index"])
                if "source_grid_index" in df.columns
                else -1,
            )
        )
    return records


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-c", "--config", required=True, help="Path to Stage B YAML config.")
    p.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print the plan; write nothing."
    )
    p.add_argument("--version", action="version", version=f"fes2xyz {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 0)))

    colvar_cfg = cfg["colvar"]
    traj_cfg = cfg["trajectory"]
    match_cfg = cfg.get("matching", {})
    out_cfg = cfg.get("output", {})
    cv_names = list(colvar_cfg["cv_columns_as"]) if "cv_columns_as" in colvar_cfg else None

    # The saddle CSV columns that hold the CVs (default: same names as COLVAR cv columns).
    csv_cv_names = cfg.get("saddle_cv_names") or cv_names
    if csv_cv_names is None:
        raise ValueError("Provide 'saddle_cv_names' (CV column names in the saddle CSV).")

    records = _records_from_csv(cfg["saddles_csv"], csv_cv_names)
    series = load_colvar(
        colvar_cfg["path"],
        cv_columns=colvar_cfg["cv_columns"],
        time_column=colvar_cfg.get("time_column", "time"),
        energy_column=colvar_cfg.get("energy_column"),
        walker_id=int(colvar_cfg.get("walker_id", 0)),
        walker_size=colvar_cfg.get("walker_size"),
    )

    if args.dry_run:
        print(f"[dry-run] fes2xyz {__version__}")
        print(
            f"[dry-run] saddles CSV: {cfg['saddles_csv']} ({len(records)} records, CVs={csv_cv_names})"
        )
        print(
            f"[dry-run] COLVAR: {series.source_path} ({series.frame.shape[0]} frames, "
            f"{series.ndim} CVs, energy={'yes' if series.energy is not None else 'no'})"
        )
        print(
            f"[dry-run] trajectory: {traj_cfg['path']} n_atoms={traj_cfg['n_atoms']} "
            f"stride={traj_cfg.get('stride', 1)} frame0_offset={traj_cfg.get('frame0_offset', 0)}"
        )
        print(
            f"[dry-run] matching: method={match_cfg.get('method', 'nearest')} "
            f"k={match_cfg.get('k', 1)} sigma={match_cfg.get('sigma')} "
            f"periodicity={match_cfg.get('periodicity')} max_distance={match_cfg.get('max_distance')}"
        )
        print(f"[dry-run] would write structures -> {out_cfg.get('structures_dir')}")
        print(f"[dry-run] would write manifest -> {out_cfg.get('manifest')}")
        return 0

    matches = match_frames(
        records,
        series,
        method=match_cfg.get("method", "nearest"),
        k=int(match_cfg.get("k", 1)),
        sigma=match_cfg.get("sigma"),
        periodicity=match_cfg.get("periodicity"),
        neighborhood=match_cfg.get("neighborhood"),
        max_distance=match_cfg.get("max_distance"),
    )
    manifest = extract_structures(
        matches,
        traj_cfg["path"],
        out_cfg["structures_dir"],
        n_atoms=int(traj_cfg["n_atoms"]),
        stride=int(traj_cfg.get("stride", 1)),
        frame0_offset=int(traj_cfg.get("frame0_offset", 0)),
        only_rank0=bool(match_cfg.get("only_rank0", True)),
        n_colvar_rows=int(series.frame.shape[0]),
        extxyz_metadata=bool(traj_cfg.get("extxyz_metadata", True)),
    )
    manifest_path = out_cfg["manifest"]
    write_manifest(manifest, manifest_path)
    write_provenance(
        manifest_path,
        {
            "tool": "extract_structures",
            "fes2xyz_version": __version__,
            "config": cfg,
            "config_hash": config_hash(cfg),
            "seed": int(cfg.get("seed", 0)),
            "sources": {
                "saddles_csv": cfg["saddles_csv"],
                "colvar": {"path": str(series.source_path), "sha256": series.source_sha256},
                "trajectory": traj_cfg["path"],
            },
        },
    )
    n_flag = int(manifest["flagged"].sum()) if len(manifest) and "flagged" in manifest else 0
    print(
        f"Wrote {len(manifest)} structures -> {out_cfg.get('structures_dir')} "
        f"({n_flag} flagged as far from any sampled frame)"
    )
    print(f"Wrote manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
