# fes2xyz

**From a free-energy surface to the atomic structures behind it.**

`fes2xyz` is a small, reproducible toolkit for metadynamics / MLIP-MD analysis. Given a reconstructed
**free-energy surface (FES)** over two collective variables and the **trajectory** that produced it,
it lets you:

1. **Find** the minima, saddle points (transition states) and barriers on the FES.
2. **Build** a minimum-energy **reaction pathway** through a sequence of states you choose — drawn on
   the FES heatmap, with an energy-vs-reaction-coordinate profile and barrier heights.
3. **Extract** the exact atomic structures (`.xyz`) from the trajectory that correspond to each
   minimum, saddle, or transition state — ready for visualization, DFT single-points, or committor /
   transition-state-validation MD.

It was developed for **the test system gold-nanocluster** Well-Tempered Metadynamics (PLUMED + CP2K), but the
pipeline is generic: any 2-D FES grid + per-frame CV file + trajectory works.

The pathway/saddle detection is built on top of **MEPSAnd** (Marcos-Alcalde *et al.*, 2020), which
`fes2xyz` drives programmatically and headlessly.

---

## Why this exists

A metadynamics FES tells you *where* the important states and barriers are (in CV space), but not
*what the cluster looks like* there. `fes2xyz` closes that loop: it maps each point of interest on the
FES back to the nearest sampled frame in your trajectory and gives you the real structure — honestly
reporting how close a sampled configuration actually was (and flagging points that were barely
visited, rather than inventing anything).

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"      # or: pip install -r requirements.txt
```

Requires Python ≥ 3.11. Core dependencies: `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`.
(MEPSAnd's optional `igraph`/`fa2_modified`/`pillow` are **not** needed — only its FES/graph core is
used, and `fes2xyz` runs it fully headless via the Agg backend.)

## Quickstart (runnable, no data needed)

A tiny synthetic double-well example ships in `data/examples/`:

```bash
python scripts/extract_saddles.py    -c config/example_stage_a.yaml   # FES -> minima/saddles + figure
python scripts/extract_pathway.py    -c config/pathway.example.yaml   # pathway + reaction profile
python scripts/extract_structures.py -c config/example_stage_b.yaml   # structures from the trajectory
```

Outputs land in `analysis_outputs/` (CSVs, figures, `.xyz` structures). Every script supports
`--help` and `--dry-run`.

## The workflow

| Step | Script | Produces |
|------|--------|----------|
| **1. Survey** | `extract_saddles.py` | labelled FES map + a table of every minimum & barrier |
| **2. Choose** | *edit a config* | pick your start/end states (and any intermediates) |
| **3. Pathway** | `extract_pathway.py` | the path on the FES heatmap + an energy-vs-reaction-coordinate profile |
| **4. Structures** | `extract_structures.py` | one `.xyz` per state/saddle + a manifest |

You pick waypoints either by editing a YAML list (`{min_id: N}` / `{cv_point: [x, y]}`) or
interactively by clicking the FES heatmap (`scripts/pick_waypoints.py`).

## Run it on your own data

See **[`USAGE.md`](USAGE.md)** — a step-by-step recipe. In short you need three aligned inputs:

- a **FES grid** (`CV1 CV2 free_energy`, e.g. from PLUMED `sum_hills`),
- a **per-frame CV file** (a PLUMED `COLVAR`-style table),
- the **trajectory** (`.xyz` / extxyz),

and you set their paths + column mapping in `config/stage_a.yaml`, `config/pathway.yaml`, and
`config/stage_b_pathway.yaml`. The tool prints exactly what it resolved (`--dry-run`) and writes a
`*.provenance.json` sidecar (input hashes, config, seed) next to every output, so results are
reproducible and auditable.

## Reproducibility & data integrity

- Every output regenerates deterministically from a config + the raw inputs (fixed seeds,
  deterministic ordering).
- Raw inputs are read-only; trajectory frames are copied **byte-for-byte** (never re-formatted).
- A point of interest with no nearby sampled frame is **flagged**, never dropped or fabricated.

## Data

This repository ships **only** a small synthetic example. Research data (the the test system FES, COLVAR and
122 MB trajectory) is **not** included — bring your own following `USAGE.md`.

## License

**GPL-3.0-or-later.** `fes2xyz` uses and redistributes the GPL-licensed MEPSAnd, so it is distributed
under the same copyleft license. See [`LICENSE`](LICENSE) and [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Citation

If `fes2xyz` is useful in your work, please cite this repository (see [`CITATION.cff`](CITATION.cff))
**and** the underlying method it builds on:

> Marcos-Alcalde, Í., López-Viñas, E. & Gómez-Puertas, P. (2020). *MEPSAnd: minimum energy path
> surface analysis over n-dimensional surfaces.* **Bioinformatics** 36, 956–958.

and, if you used PLUMED for the FES/CVs, the PLUMED papers (see `THIRD_PARTY.md`).

## Acknowledgements

Built on **MEPSAnd** / **MEPSA** (Gómez-Puertas group, CBM-CSIC) — see [`THIRD_PARTY.md`](THIRD_PARTY.md).
Originally developed for the test system nanocluster Well-Tempered Metadynamics.
