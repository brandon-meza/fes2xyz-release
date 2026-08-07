# MANIFEST

Inventory of the public repository (excludes `.venv/`, `__pycache__/`, generated `analysis_outputs/`,
and study-private files listed at the bottom).

## Docs & legal
- `README.md` — overview, install, workflow, license, citations.
- `USAGE.md` — step-by-step recipe for running on your own data.
- `LICENSE` — GNU GPL v3.
- `THIRD_PARTY.md` — bundled/required components, licenses, and citations (MEPSAnd, MEPSA, PLUMED).
- `CITATION.cff` — how to cite this repository.

## Package (`fes2xyz/`)
- `_mepsand_loader.py` — headless import shim for MEPSAnd.
- `io.py` — table/PLUMED readers, xyz frame slicing + extxyz metadata.
- `fes.py` — `FESGrid`, `load_fes`, `FESNetwork`.
- `path/pathways.py` — minima/saddle/barrier/maxima extraction + multi-waypoint `build_pathway`.
- `structure_extraction.py` — CV→frame matching + verbatim xyz extraction.
- `plotting.py` — labelled FES map, pathway-on-FES, reaction-coordinate profile (Agg).
- `utils.py` — config, seeding, provenance/hashing.

## Scripts / config / tests
- `scripts/extract_saddles.py`, `extract_pathway.py`, `extract_structures.py`, `pick_waypoints.py`.
- `config/*.example.yaml` — templates; `config/example_stage_a.yaml` / `example_stage_b.yaml` — the
  runnable synthetic example.
- `tests/` — 47 tests + `conftest.py` synthetic fixtures.

## Data / vendored
- `data/examples/` — tiny synthetic double-well FES + COLVAR + xyz (the runnable demo).
- `MEPSAnd-v1.7/`, `mepsa_1.4_3.x.py`, `1.4_changelog.txt` — upstream MEPSA/MEPSAnd (GPL); MEPSAnd is
  wrapped, not modified.

## Build
- `pyproject.toml` — metadata, deps, ruff + pytest config.
- `requirements.txt` — pinned environment.

## Not published (study-private; kept locally, shared directly)
`plumed.in`, the real-data configs (`config/stage_a.yaml`, `stage_b.yaml`, `pathway.yaml`,
`stage_b_pathway.yaml`), `background.md`, and the internal development notes — these
contain the specific the test system setup and preliminary results, and are kept in a private
companion repository.
