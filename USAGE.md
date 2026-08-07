# USAGE — the recipe for running fes2xyz on your own data

> Hand this to a collaborator to run the pipeline on their own metadynamics / MLIP-MD data. The repo
> ships only a tiny **synthetic** example (`data/examples/`) plus **config templates**
> (`config/*.example.yaml`). You copy a template, point it at your data, and run.

You need three **aligned** inputs:

1. **FES grid** — a whitespace table `CV1 CV2 free_energy` (e.g. PLUMED `sum_hills`; `#`/blank lines
   and a trailing error column are handled).
2. **Per-frame CV file** — a PLUMED `COLVAR`-style table with time + the two CVs per frame.
3. **Trajectory** — `.xyz` / extxyz, one frame per COLVAR row (or a fixed stride between them).

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

Every script supports `--help` and `--dry-run` (validate inputs + print the plan, write nothing).
Raw inputs are never modified; all outputs go to `analysis_outputs/`.

---

## Try it first on the synthetic example (no data needed)

```bash
python scripts/extract_saddles.py    -c config/example_stage_a.yaml
python scripts/extract_pathway.py    -c config/pathway.example.yaml
python scripts/extract_structures.py -c config/example_stage_b.yaml
```

Look in `analysis_outputs/` at the CSVs, the figures, and the extracted `.xyz`. Then reproduce the
same four steps on your own data below.

---

## Step 1 — Survey your FES (minima + barriers)

Make your own config from the template and edit the `fes:` block:

```bash
cp config/stage_a.example.yaml config/stage_a.yaml
```

Set in `config/stage_a.yaml`:
```yaml
fes:
  path: mydata/FES.dat
  cv_names: [cv1, cv2]        # your CV names (for axis labels / CSV columns)
  has_error_column: false     # true if a 4th column is a per-point error
  energy_offset: min          # shift so the global minimum = 0
network:
  periodicity: null           # e.g. [360.0, null] if a CV is periodic
basins:
  auto: true
  inventory_only: true        # clean survey: label every minimum + barrier, no path yet
extras:
  all_minima: true
  all_barriers: true
  all_maxima: true
output:
  csv: analysis_outputs/csv/saddles.csv
  figure: analysis_outputs/figures/fes_saddles.png
```
```bash
python scripts/extract_saddles.py -c config/stage_a.yaml
```

Open `fes_saddles.png` (every minimum is a numbered white circle; barriers are magenta squares) and
`saddles.csv`. Note the `cluster_id`s of the minima you want to connect.

## Step 2 — Choose the transition (waypoints)

```bash
cp config/pathway.example.yaml config/pathway.yaml
```
Edit the `fes:` block to point at your FES (same as Step 1), then set the ordered waypoints:
```yaml
pathway:
  waypoints:
    - {min_id: 0}                       # a minimum, by cluster_id from Step 1
    - {cv_point: [0.9, -3.0]}           # or a CV coordinate -> snaps to the nearest minimum
    - {cv_point: [1.1, -3.7], snap: false}   # or force through an arbitrary point
  sigma: null                            # optional per-CV scaling for the reaction coordinate
```
Two waypoints = a simple A→B path; add intermediates to route through them.

**Or pick by clicking** (needs a display):
```bash
python scripts/pick_waypoints.py --fes mydata/FES.dat --cv-names cv1 cv2 \
    --minima analysis_outputs/csv/saddles.csv --out analysis_outputs/waypoints.yaml
# keys: f = free point, m = snap-to-minimum, u = undo, w = write & close
```
then set `waypoints_file: analysis_outputs/waypoints.yaml` in `config/pathway.yaml`.

## Step 3 — Build the pathway + profile

```bash
python scripts/extract_pathway.py -c config/pathway.yaml
```
Produces `fes_pathway.png` (path on the heatmap), `reaction_profile.png` (energy vs reaction
coordinate, forward barriers ΔE‡ annotated), and `pathway_records.csv`. Re-run after editing
waypoints — it's fast and deterministic.

## Step 4 — Extract the structures from your trajectory

```bash
cp config/stage_b.example.yaml config/stage_b.yaml
```
Edit `config/stage_b.yaml` — the key part is telling it which columns are which and how the COLVAR
rows map to trajectory frames:
```yaml
saddles_csv: analysis_outputs/csv/pathway_records.csv   # from Step 3 (or saddles.csv from Step 1)
saddle_cv_names: [cv1, cv2]
colvar:
  path: mydata/COLVAR
  cv_columns: [1, 2]        # column NAMES (if a "#! FIELDS" header) or 0-based indices
  time_column: 0
  energy_column: null       # per-frame PE column, if present
  walker_size: null         # e.g. 2500 if the file concatenates fixed-length walker blocks
trajectory:
  path: mydata/traj.xyz
  n_atoms: 55
  stride: 1                 # trajectory-dump stride relative to COLVAR rows
  frame0_offset: 0          # COLVAR row that corresponds to trajectory frame 0
matching:
  method: nearest           # nearest | knn (set k) | min_energy (needs an energy column)
  sigma: null               # per-CV scale, e.g. the metadynamics hill widths
  max_distance: 2.0         # flag points with no sampled frame within this (never dropped)
output:
  structures_dir: analysis_outputs/structures
  manifest: analysis_outputs/csv/structure_manifest.csv
```
```bash
python scripts/extract_structures.py -c config/stage_b.yaml
```

You get one `.xyz` per waypoint and per saddle in `analysis_outputs/structures/`, plus a manifest
with, for each point: the trajectory frame, `cv_distance` (how close the nearest sampled frame was),
per-frame energy (from the extxyz `E=` comment, if present), and a `flagged` column.

**Reading the manifest:** small `cv_distance` (≲1) = a real sampled structure sits right there.
`flagged = True` = the nearest frame was far (beyond `max_distance`); the point was barely sampled,
so treat that structure with caution (it is reported, never faked).

---

## Tips

| Want to… | Where | How |
|---|---|---|
| More structures per point | `stage_b` → `matching` | `method: knn`, `k: 5`, `only_rank0: false` |
| Weight CVs by their natural scale | `matching.sigma` | e.g. your metadynamics `SIGMA` values |
| Handle a periodic CV | `network.periodicity` (Step 1/3) + `matching.periodicity` (Step 4) | set the period per CV |
| Speed up a very large FES grid | `fes.coarsen` | `3` keeps every 3rd bin per axis |
| See what a run will do | any script | add `--dry-run` |

Every output has a `*.provenance.json` sidecar (input SHA-256, config, seed) so results are
reproducible and auditable.
