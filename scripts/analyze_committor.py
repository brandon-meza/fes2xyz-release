#!/usr/bin/env python3
"""Committor / TS-validation ANALYSIS of exported shot trajectories (no MD, no potential).

Reads a set of short "shot" trajectories a collaborator exports (CP2K ``.xyz``/extxyz), classifies
each shot's final structure into basin A or B (Kabsch-RMSD to reference minima, or nearest CV), and
reports the committor p_B + Wilson CI + quality, per-shot assignments, and (optionally) interpolated
bisection candidates between one A-committed and one B-committed shot to locate the true dividing
structure.  We do NOT run any dynamics — that stays on the collaborator's CP2K/DeePMD engine.
"""

from __future__ import annotations

import argparse
import glob
import sys

from _bootstrap import ensure_fes2xyz_importable

ensure_fes2xyz_importable()

import pandas as pd  # noqa: E402

from fes2xyz import __version__  # noqa: E402
from fes2xyz.io import count_xyz_frames, read_xyz_frame  # noqa: E402
from fes2xyz.md.committor_analysis import (  # noqa: E402
    ShotResult,
    bisection_candidates,
    classify_by_rmsd,
    committor,
    final_frame_coords,
    parse_xyz_frame_coords,
    write_xyz,
)
from fes2xyz.utils import config_hash, load_config, set_seed, write_provenance  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-c", "--config", required=True, help="Path to committor-analysis YAML config.")
    p.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print the plan; write nothing."
    )
    p.add_argument("--version", action="version", version=f"fes2xyz {__version__}")
    return p


def _ref_coords(ref_xyz: str, n_atoms: int):
    _, coords = parse_xyz_frame_coords(read_xyz_frame(ref_xyz, 0, n_atoms))
    return coords


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 0)))

    n_atoms = int(cfg["n_atoms"])
    basins = cfg["basins"]  # {A: {label, ref_xyz}, B: {label, ref_xyz}}
    label_a, label_b = basins["A"]["label"], basins["B"]["label"]
    shots = sorted(glob.glob(cfg["shots"]["glob"]))
    out = cfg.get("output", {})
    cls = cfg.get("classify", {})

    if not shots:
        raise SystemExit(f"No shot trajectories matched {cfg['shots']['glob']!r}.")

    if args.dry_run:
        print(f"[dry-run] fes2xyz {__version__}")
        print(f"[dry-run] {len(shots)} shot trajectories; n_atoms={n_atoms}")
        print(
            f"[dry-run] basins: A={label_a} ({basins['A']['ref_xyz']}), B={label_b} ({basins['B']['ref_xyz']})"
        )
        print(f"[dry-run] classifier: {cls.get('method', 'rmsd')} max_rmsd={cls.get('max_rmsd')}")
        print(f"[dry-run] would write -> {out.get('summary_csv')}, {out.get('per_shot_csv')}")
        return 0

    references = {
        label_a: _ref_coords(basins["A"]["ref_xyz"], n_atoms),
        label_b: _ref_coords(basins["B"]["ref_xyz"], n_atoms),
    }

    results: list[ShotResult] = []
    rows = []
    a_example = b_example = None
    for sp in shots:
        n_frames = count_xyz_frames(sp, n_atoms)
        coords = final_frame_coords(sp, n_atoms)
        basin, detail = classify_by_rmsd(coords, references, max_rmsd=cls.get("max_rmsd"))
        results.append(ShotResult(shot_id=sp, basin=basin, detail=detail))
        row = {"shot": sp, "n_frames": n_frames, "basin": basin}
        for lbl, d in detail.items():
            row[f"rmsd_{lbl}"] = d
        rows.append(row)
        if basin == label_a and a_example is None:
            a_example = (sp, coords)
        if basin == label_b and b_example is None:
            b_example = (sp, coords)

    comm = committor(results, label_a, label_b)
    print(
        f"Committor: N={len(results)}  {label_a}={comm.n_a}  {label_b}={comm.n_b}  "
        f"unclassified={comm.n_unclassified}\n"
        f"  p_B({label_b}) = {comm.p_b:.3f}  (95% CI {comm.ci_low:.3f}-{comm.ci_high:.3f})  "
        f"quality={comm.quality:.3f}  [1=ideal TS @0.5, 0=fully committed]"
    )

    per_shot_csv = out.get("per_shot_csv")
    if per_shot_csv:
        pd.DataFrame(rows).to_csv(per_shot_csv, index=False)
        print(f"Wrote per-shot classification -> {per_shot_csv}")

    summary_csv = out.get("summary_csv")
    if summary_csv:
        pd.DataFrame(
            [
                {
                    "ts_id": cfg.get("ts_id", "shooting_point"),
                    "n_trajectories": len(results),
                    f"n_to_{label_a}": comm.n_a,
                    f"n_to_{label_b}": comm.n_b,
                    "n_unclassified": comm.n_unclassified,
                    "p_A": (1 - comm.p_b) if comm.n_committed else float("nan"),
                    "p_B": comm.p_b,
                    "committor_quality": comm.quality,
                }
            ]
        ).to_csv(summary_csv, index=False)
        write_provenance(
            summary_csv,
            {
                "tool": "analyze_committor",
                "fes2xyz_version": __version__,
                "config": cfg,
                "config_hash": config_hash(cfg),
                "seed": int(cfg.get("seed", 0)),
                "n_shots": len(results),
            },
        )
        print(f"Wrote committor summary -> {summary_csv}")

    # Bisection candidates between an A-committed and a B-committed shot (locate the divide).
    bis_dir = out.get("bisection_dir")
    if bis_dir and a_example and b_example:
        species, _ = parse_xyz_frame_coords(
            read_xyz_frame(a_example[0], count_xyz_frames(a_example[0], n_atoms) - 1, n_atoms)
        )
        cands = bisection_candidates(
            a_example[1], b_example[1], fractions=cfg.get("bisection_fractions", [0.25, 0.5, 0.75])
        )
        for frac, c in zip(cfg.get("bisection_fractions", [0.25, 0.5, 0.75]), cands, strict=True):
            w = write_xyz(
                c,
                species,
                f"{bis_dir}/bisect_{frac:.2f}.xyz",
                comment=f"bisection frac={frac} between {label_a} and {label_b} shots",
            )
            print(f"Wrote bisection candidate -> {w}")
    elif bis_dir:
        print("Bisection skipped: need at least one shot committed to each basin.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
