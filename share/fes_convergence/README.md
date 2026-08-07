# FES convergence + walker-recrossing check (from PLUMED HILLS)

A small, self-contained tool to check whether a **well-tempered metadynamics** free-energy
surface is **converged** for a chosen pair of basins, and to see the **walker diffusivity**
(recrossing) that underpins it. Everything is computed **from the HILLS files** — no PLUMED
install and no trajectory needed.

## What you get
- `fes_convergence_profile_final.png` — one figure with:
  - **left**: the free-energy profile between two basins A→B, reconstructed at increasing
    simulation times, converging onto the 2nd-half ensemble (bold ± σ). 1st-half of the run
    dashed, 2nd-half solid.
  - **right**: per-walker reaction-coordinate traces (diffusivity) + a bar chart of how many
    times each walker commits a crossing into basin B.
- `fes_convergence.csv` — barrier and ΔF at each time cut.
- `fes_convergence_profiles.npz` — all arrays, so the figure can be rebuilt without redoing
  the reconstruction.

## Requirements
Python 3 with **numpy** and **matplotlib** only (no scipy, no PLUMED).
```
pip install numpy matplotlib
```

## Run it (two steps)
```bash
# 1) reconstruct + compute metrics  (point --hills-dir at your folder of HILLS.* files)
python analyze_fes_convergence.py --hills-dir /path/to/Hills

# 2) draw the figure from the saved .npz
python plot_fes_convergence.py
```
On a headless machine prefix with `env -u DISPLAY`.

### Choosing the pair of basins
Pass approximate CV coordinates of the two basins (they snap to the nearest reconstructed
minimum). Defaults are the the test system `min0 → min4`:
```bash
python analyze_fes_convergence.py --hills-dir /path/to/Hills \
    --point-a 0.931 -3.060 --label-a min0 \
    --point-b 0.961 -3.001 --label-b min1
```
Other useful knobs: `--nslices` (number of time cuts / profiles, default 30),
`--grid` (FES grid resolution), `--dwell` (min frames to count a committed crossing).

## How convergence is judged
The reconstructions are ordered in time and split in half:
- **1st half** (~0–50 % of the run): transient — the wells are still filling.
- **2nd half** (~50–100 %): the converged regime — the estimate has stopped trending.

Two independent, **non-circular** checks (neither compares to the single final snapshot):
1. **Barrier over the 2nd half = mean ± std.** The mean is the barrier; the std is its
   converged uncertainty. Early transients are excluded so they don't bias/inflate it.
2. **1st-half vs 2nd-half FES RMS.** The FES built from the *first* half of the hills is
   compared to the FES from the *second* half (two disjoint data sets). Small RMS ⇒ the
   answer doesn't depend on which half you use ⇒ converged (split-half / block idea).
Plus the **walker recrossing** count (dynamical evidence): a converged barrier should have
walkers crossing the A|B dividing line back and forth many times.

## What "well tempered" means here
For a bias factor γ the free energy is F(s) = −γ/(γ−1)·V_bias(s); with the large γ in this
run that prefactor ≈ 1, so F ≈ −(sum of hills), shifted so its minimum is 0. Kernels are the
separable (`multivariate false`) Gaussians from the HILLS header.
