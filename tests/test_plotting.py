"""Smoke tests for the FES / pathway plots (Agg backend)."""

from __future__ import annotations

from fes2xyz.fes import FESNetwork, load_fes
from fes2xyz.path.pathways import build_pathway, extract_all_minima
from fes2xyz.plotting import plot_fes_with_saddles, plot_pathway_on_fes, plot_reaction_profile


def test_plot_fes_with_saddles(double_well_fes, tmp_path):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    recs = extract_all_minima(net)
    out = plot_fes_with_saddles(grid, recs, tmp_path / "fes.png")
    assert out is not None and out.exists() and out.stat().st_size > 0


def test_plot_pathway_and_profile(three_well_fes, tmp_path):
    grid = load_fes(three_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    pw = build_pathway(net, [{"cv_point": [-2.0, 0.0]}, {"cv_point": [2.0, 0.0]}])
    f1 = plot_pathway_on_fes(grid, pw, tmp_path / "fes_path.png")
    f2 = plot_reaction_profile(pw, tmp_path / "profile.png")
    assert f1 is not None and f1.exists() and f1.stat().st_size > 0
    assert f2.exists() and f2.stat().st_size > 0
