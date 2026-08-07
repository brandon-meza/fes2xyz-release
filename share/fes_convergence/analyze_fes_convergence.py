#!/usr/bin/env python3
"""Validate WTMetaD FES convergence for a chosen COUPLE OF BASINS (A, B), and show the
walker diffusivity/recrossing that underpins it — all from the multiple-walker HILLS files.

WHAT IT DOES
  1. Reconstructs the free energy F(s) from the HILLS at a series of increasing simulation
     times (pure numpy; well-tempered rescaling  F = -gamma/(gamma-1) * V_bias).
  2. Projects F onto the straight reaction coordinate between the two basins A -> B and
     tracks how the A->B barrier settles with time  ==> convergence of the FES.
  3. Uses each walker's own hill-deposition track (the HILLS cv columns ARE the walker
     positions in CV space) to measure how many times each walker RECROSSES the A|B
     dividing line  ==> diffusive sampling (the dynamical half of convergence).

CONVERGENCE METRICS reported (none rely on the self-referential final snapshot):
  - barrier over the 2nd half of the run = mean +/- std  (std = converged uncertainty)
  - net linear drift over the 2nd half   (should be ~0)
  - RMS difference between the 1st-half and 2nd-half FES (two DISJOINT hill sets)
  - per-walker recrossings of the A|B dividing line (diffusive sampling)

USAGE — works for ANY couple of points; pass approximate CV coords, they snap to the
nearest reconstructed minimum:
  # default: min0 -> min4
  python scripts/analyze_fes_convergence.py
  # a lower-barrier pair, e.g. min0 -> min1:
  python scripts/analyze_fes_convergence.py \
      --point-a 0.931 -3.060 --label-a min0 \
      --point-b 0.961 -3.001 --label-b min1
Writes analysis_outputs/csv/fes_convergence_profiles.npz (-> scripts/plot_fes_convergence.py)
and a .csv, and prints the metrics.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np

SIGMA = np.array([0.015, 0.040])  # CV kernel widths (from plumed.in); used for scaling


def bilinear(xs, ys, fes, pts):
    """Bilinear interpolation of fes (grid xs x ys) at query points pts (m, 2)."""
    x, y = pts[:, 0], pts[:, 1]
    ix = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
    tx = (x - xs[ix]) / (xs[ix + 1] - xs[ix])
    ty = (y - ys[iy]) / (ys[iy + 1] - ys[iy])
    return (fes[ix, iy] * (1 - tx) * (1 - ty) + fes[ix + 1, iy] * tx * (1 - ty)
            + fes[ix, iy + 1] * (1 - tx) * ty + fes[ix + 1, iy + 1] * tx * ty)


def load_walkers(hills_dir):
    """Return (walkers, gamma): one (n_hills, 6) array per walker file, and the biasfactor.

    Columns kept: time, cv1, cv2, sigma1, sigma2, height.
    """
    files = sorted(glob.glob(os.path.join(hills_dir, "HILLS*")))
    if not files:
        raise SystemExit(f"no HILLS* files found in {hills_dir}")
    walkers, gamma = [], None
    for f in files:
        a = np.loadtxt(f, comments="#")
        walkers.append(a[:, :6])
        gamma = float(a[0, 6]) if gamma is None else gamma
    print(f"loaded {len(files)} walker files, "
          f"{sum(len(w) for w in walkers)} hills, biasfactor gamma = {gamma}")
    return walkers, gamma


def reconstruct(hills, gamma, t_cuts, nx=140, ny=140, pad=0.06):
    """FES(s) at each cut time. hills sorted by time. Returns (xs, ys, [FES per cut]).

    Kernels are separable (plumed multivariate=false), so each time segment's bias is one
    vectorised matmul; segments are added cumulatively across the cut times.
    """
    t, cx, cy, sx, sy, h = (hills[:, i] for i in range(6))
    xs = np.linspace(cx.min() - pad, cx.max() + pad, nx)
    ys = np.linspace(cy.min() - pad, cy.max() + pad, ny)
    wt = gamma / (gamma - 1.0)

    def seg_bias(lo, hi):
        if hi <= lo:
            return np.zeros((nx, ny))
        gx = np.exp(-0.5 * ((xs[None, :] - cx[lo:hi, None]) / sx[lo:hi, None]) ** 2)
        gy = np.exp(-0.5 * ((ys[None, :] - cy[lo:hi, None]) / sy[lo:hi, None]) ** 2)
        return (gx * h[lo:hi, None]).T @ gy

    bias, snaps, prev = np.zeros((nx, ny)), [], 0
    for cut in t_cuts:
        idx = int(np.searchsorted(t, cut, side="right"))
        bias = bias + seg_bias(prev, idx)
        prev = idx
        fes = -wt * bias
        snaps.append(fes - fes.min())
    return xs, ys, snaps


def local_minima(fes):
    m = np.ones_like(fes, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                m &= fes <= np.roll(np.roll(fes, dx, 0), dy, 1)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return m


def snap_to_min(xs, ys, fes, target, max_d=0.08):
    """Return the reconstructed local minimum nearest `target` (else `target` itself)."""
    target = np.asarray(target, float)
    ii, jj = np.where(local_minima(fes))
    best, out = np.inf, target
    for i, j in zip(ii, jj, strict=True):
        p = np.array([xs[i], ys[j]])
        d = np.hypot(*(p - target))
        if d < best and d < max_d:
            best, out = d, p
    return out


def profile(xs, ys, fes, a, b, n=200):
    """FES sampled along the straight CV segment a->b (rc: 0=a ... 1=b)."""
    ts = np.linspace(0, 1, n)
    pts = a[None, :] + ts[:, None] * (b - a)[None, :]
    return ts, bilinear(xs, ys, fes, pts)


def reaction_coord(cv, a, b):
    """Signed progress of CV frames along a->b in sigma-scaled space (0 at a, 1 at b)."""
    d = (b - a) / SIGMA
    return ((cv - a) / SIGMA @ d) / (d @ d)


def debounce(mask, D):
    """Collapse runs shorter than D frames into the neighbouring state (removes jitter)."""
    b = mask.astype(int).copy()
    n, i, runs = len(b), 0, []
    while i < n:
        j = i
        while j < n and b[j] == b[i]:
            j += 1
        runs.append((b[i], i, j))
        i = j
    for k, (_v, s, e) in enumerate(runs):
        if e - s < D and 0 < k < len(runs):
            b[s:e] = runs[k - 1][0]
    return b.astype(bool)


def walker_recrossings(walkers, a, b, dwell=10):
    """Per-walker A->B reaction coordinate and committed crossings into the B side (s>0.5)."""
    ss, entries = [], []
    for w in walkers:
        s = reaction_coord(w[:, 1:3], a, b)
        ss.append(s)
        inB = debounce(s > 0.5, dwell)
        ent = int(((inB[1:]) & (~inB[:-1])).sum() + (1 if inB[0] else 0))
        entries.append(ent)
    return np.array(ss), np.array(entries)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hills-dir", default="data/test/hills_extracted/Hills")
    ap.add_argument("--point-a", nargs=2, type=float, default=[0.931, -3.060],
                    metavar=("CV1", "CV2"), help="approx CV coords of basin A (start)")
    ap.add_argument("--point-b", nargs=2, type=float, default=[1.083, -3.909],
                    metavar=("CV1", "CV2"), help="approx CV coords of basin B (end)")
    ap.add_argument("--label-a", default="min0")
    ap.add_argument("--label-b", default="min4")
    ap.add_argument("--nslices", type=int, default=30, help="number of time cuts / profiles")
    ap.add_argument("--grid", type=int, default=140)
    ap.add_argument("--dwell", type=int, default=10, help="min frames to count a crossing")
    ap.add_argument("--out-csv", default="analysis_outputs/csv/fes_convergence.csv")
    ap.add_argument("--out-npz",
                    default="analysis_outputs/csv/fes_convergence_profiles.npz")
    args = ap.parse_args()

    walkers, gamma = load_walkers(args.hills_dir)
    hills = np.vstack(walkers)
    hills = hills[np.argsort(hills[:, 0], kind="stable")]
    tmax = hills[:, 0].max()
    t_cuts = np.linspace(tmax / args.nslices, tmax, args.nslices)
    xs, ys, snaps = reconstruct(hills, gamma, t_cuts, nx=args.grid, ny=args.grid)

    A = snap_to_min(xs, ys, snaps[-1], args.point_a)
    B = snap_to_min(xs, ys, snaps[-1], args.point_b)
    print(f"{args.label_a} = ({A[0]:.3f}, {A[1]:.3f})   "
          f"{args.label_b} = ({B[0]:.3f}, {B[1]:.3f})")

    # profiles along A->B, each referenced to its own value at rc=0 (basin A)
    times = t_cuts.copy()
    prof_list = [profile(xs, ys, fes, A, B)[1] for fes in snaps]
    rc = profile(xs, ys, snaps[-1], A, B)[0]
    prof_arr = np.array(prof_list)
    prof_arr = prof_arr - prof_arr[:, [0]]
    barrier_arr, dF_arr = prof_arr.max(axis=1), prof_arr[:, -1]

    # convergence metrics (2nd-half ensemble; first-vs-second half; no final-snapshot bias)
    half = slice(len(times) // 2, None)
    mean_prof, std_prof = prof_arr[half].mean(0), prof_arr[half].std(0)
    barr_mean, barr_std = float(barrier_arr[half].mean()), float(barrier_arr[half].std())
    drift = float(np.polyfit(times[half], barrier_arr[half], 1)[0]) * (
        times[half][-1] - times[half][0])
    fh = prof_arr[: len(times) // 2].mean(0)
    rms_half = float(np.sqrt(np.mean((fh - mean_prof) ** 2)))

    # walker diffusivity / recrossing of the A|B dividing line (from the HILLS tracks)
    walker_s, walker_cross = walker_recrossings(walkers, A, B, dwell=args.dwell)
    n_reach = int((walker_cross > 0).sum())
    total_cross = int(walker_cross.sum())
    recross = int((walker_cross[walker_cross > 0] - 1).sum())
    residence = float(np.mean([(debounce(s > 0.5, args.dwell)).mean() for s in walker_s]))

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, rc=rc, profiles=prof_arr, times=times, tmax=tmax,
             A=A, B=B, label_a=args.label_a, label_b=args.label_b,
             mean_prof=mean_prof, std_prof=std_prof, barrier=barrier_arr, dF=dF_arr,
             barr_mean=barr_mean, barr_std=barr_std, drift=drift, rms_half=rms_half,
             walker_s=walker_s, walker_cross=walker_cross, dwell=args.dwell,
             n_reach=n_reach, total_cross=total_cross, recross=recross,
             residence=residence, n_walkers=len(walkers))
    with open(args.out_csv, "w") as fh_:
        fh_.write("sim_time,time_fraction,dF_eV,barrier_eV\n")
        for tc, dF, ba in zip(times, dF_arr, barrier_arr, strict=True):
            fh_.write(f"{tc:.1f},{tc/tmax:.4f},{dF:.4f},{ba:.4f}\n")

    print(f"\n=== {args.label_a} -> {args.label_b} convergence ===")
    print(f"FINAL barrier = {barrier_arr[-1]:.3f} eV, dF = {dF_arr[-1]:.3f} eV")
    print(f"2nd-half barrier = {barr_mean:.3f} +/- {barr_std:.3f} eV  "
          f"(std = converged uncertainty; drift {drift*1000:+.0f} meV)")
    print(f"1st-half vs 2nd-half FES RMS = {rms_half*1000:.0f} meV")
    conv = barr_std < 0.06 and abs(drift) < 0.05
    print(f"VERDICT: {'CONVERGED' if conv else 'NOT yet converged'}")
    print("\n=== walker diffusivity (dividing line at rc=0.5) ===")
    print(f"{args.label_b} reached by {n_reach}/{len(walkers)} walkers; "
          f"{total_cross} committed crossings; {recross} recrossings; "
          f"residence {residence*100:.0f}%")
    print(f"\nwrote {args.out_npz}\nwrote {args.out_csv}")
    print("(build the figure with scripts/plot_fes_convergence.py)")


if __name__ == "__main__":
    main()
