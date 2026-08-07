"""Tests for the hill-summation engine (Stage 1 prerequisite).

`scripts/analyze_fes_convergence.py::reconstruct` had ZERO coverage and carried two real
defects, both found in Stage 0 by comparing against the recorded `metad.bias` column:

  1. it applied a gamma/(gamma-1) prefactor -- but the verified well-tempered identity is
     F(s) = -sum(hills), so that prefactor inflates every free energy by gamma/(gamma-1):
     0.17% at gamma=581.2 (10 K) but 5.2% at gamma=20.34 (300 K), i.e. ~26 meV on a
     0.5 eV barrier -- larger than the +/-0.02 eV we quote.
  2. it summed PLAIN gaussians, while PLUMED deposits STRETCHED gaussians (dp2 cutoff
     6.25, renormalised).  Summing plain kernels over-counts the tails of tens of
     thousands of hills (~1.2% median error on the real data).

These tests pin the corrected behaviour analytically, and the decisive one checks the
fast local-stencil implementation against a brute-force direct sum.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts._dataset import (  # noqa: E402
    DP2_CUTOFF, _EXP_CUT, _STRETCH_A, fes_grid_from_hills, hills_to_grid, sum_hills,
)


def make_hill(t=1.0, cx=0.0, cy=0.0, sx=0.1, sy=0.2, h=0.01, gamma=581.2):
    return np.array([[t, cx, cy, sx, sy, h, gamma, 0.0]])


def test_stretched_kernel_is_unity_at_its_own_centre():
    """(exp(0) - e_cut) * A == 1 exactly, so a hill contributes exactly `h` at its centre."""
    assert (1.0 - _EXP_CUT) * _STRETCH_A == pytest.approx(1.0, abs=1e-15)
    got = sum_hills(make_hill(h=0.0137), np.array([[0.0, 0.0]]))
    assert got[0] == pytest.approx(0.0137, rel=1e-12)


def test_stretched_kernel_is_exactly_zero_beyond_cutoff():
    """Plain gaussians would leak a small tail here; the stretched kernel must give 0."""
    # dp2 = 0.5*(dx^2+dy^2) with dx = d/sx; put the probe just outside dp2 = 6.25
    sx = 0.1
    d = np.sqrt(2 * DP2_CUTOFF) * sx * 1.0001
    got = sum_hills(make_hill(sx=sx, sy=1e9, h=1.0), np.array([[d, 0.0]]))
    assert got[0] == 0.0
    # and just inside the cutoff it must be strictly positive but tiny
    inside = sum_hills(make_hill(sx=sx, sy=1e9, h=1.0),
                       np.array([[np.sqrt(2 * DP2_CUTOFF) * sx * 0.999, 0.0]]))
    assert 0.0 < inside[0] < 1e-3


def test_hills_superpose_linearly():
    a, b = make_hill(cx=-0.5, h=0.01), make_hill(cx=+0.5, h=0.02)
    pts = np.array([[0.0, 0.0], [-0.5, 0.0], [0.5, 0.0]])
    both = sum_hills(np.vstack([a, b]), pts)
    assert both == pytest.approx(sum_hills(a, pts) + sum_hills(b, pts), rel=1e-12)


def test_time_filter_is_inclusive_upper_bound():
    h = np.vstack([make_hill(t=1.0, h=0.01), make_hill(t=2.0, h=0.02)])
    pts = np.array([[0.0, 0.0]])
    assert sum_hills(h, pts, t_max=0.5)[0] == 0.0
    assert sum_hills(h, pts, t_max=1.0)[0] == pytest.approx(0.01, rel=1e-12)
    assert sum_hills(h, pts, t_max=2.0)[0] == pytest.approx(0.03, rel=1e-12)


def test_grid_stencil_matches_brute_force():
    """DECISIVE: the fast local-stencil grid must equal a direct per-point evaluation.

    This is what licenses using the stencil on 40k-48k hills.
    """
    rng = np.random.default_rng(0)
    n = 200
    hills = np.column_stack([
        np.arange(1, n + 1, dtype=float),
        rng.uniform(0.7, 1.3, n),
        rng.uniform(-4.0, -2.5, n),
        np.full(n, 0.015),
        np.full(n, 0.040),
        rng.uniform(0.001, 0.010, n),
        np.full(n, 581.2),
        np.zeros(n),
    ])
    xs = np.linspace(0.65, 1.35, 60)
    ys = np.linspace(-4.2, -2.3, 55)
    grid = hills_to_grid(hills, xs, ys, [hills[-1, 0]])[0]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    brute = sum_hills(hills, np.column_stack([X.ravel(), Y.ravel()])).reshape(grid.shape)
    assert np.abs(grid - brute).max() < 1e-12


def test_grid_cumulative_time_slices_are_consistent():
    rng = np.random.default_rng(1)
    n = 60
    hills = np.column_stack([
        np.arange(1, n + 1, dtype=float),
        rng.uniform(0.8, 1.2, n), rng.uniform(-3.6, -2.8, n),
        np.full(n, 0.015), np.full(n, 0.040),
        np.full(n, 0.005), np.full(n, 581.2), np.zeros(n),
    ])
    xs, ys = np.linspace(0.7, 1.3, 40), np.linspace(-3.8, -2.6, 38)
    cuts = [20.0, 40.0, 60.0]
    snaps = hills_to_grid(hills, xs, ys, cuts)
    assert len(snaps) == 3
    # each snapshot must equal a fresh sum over hills up to that cut
    for cut, snap in zip(cuts, snaps):
        fresh = hills_to_grid(hills[hills[:, 0] <= cut], xs, ys, [cut])[0]
        assert np.abs(snap - fresh).max() < 1e-12
    # and the accumulation must be monotone (all heights positive)
    assert np.all(snaps[1] >= snaps[0] - 1e-15)
    assert np.all(snaps[2] >= snaps[1] - 1e-15)


def test_wt_identity_no_gamma_prefactor():
    """F(s) = -sum(hills).  A gamma/(gamma-1) prefactor is the bug this pins down.

    At gamma=20.34 that prefactor is 1.0517, so the wrong code would be 5.2% steeper.
    """
    hills = make_hill(cx=1.0, cy=-3.0, h=0.01, gamma=20.34)
    xs, ys = np.linspace(0.9, 1.1, 21), np.linspace(-3.1, -2.9, 21)
    fes = fes_grid_from_hills(hills, xs, ys, [1.0])[0]
    raw = hills_to_grid(hills, xs, ys, [1.0])[0]
    assert fes == pytest.approx(-raw, rel=1e-12)
    # explicit guard against the historical bug
    wrong = -(20.34 / 19.34) * raw
    depth = abs(fes.min())
    assert abs(wrong.min()) > depth * 1.05, "gamma prefactor must NOT be applied"


def test_empty_and_degenerate_inputs():
    xs, ys = np.linspace(0, 1, 5), np.linspace(0, 1, 5)
    empty = np.zeros((0, 8))
    assert np.all(hills_to_grid(empty, xs, ys, [1.0])[0] == 0.0)
    assert sum_hills(empty, np.array([[0.5, 0.5]]))[0] == 0.0
    # a hill entirely off-grid must contribute nothing, not raise
    far = make_hill(cx=100.0, cy=100.0)
    assert np.all(hills_to_grid(far, xs, ys, [1.0])[0] == 0.0)
