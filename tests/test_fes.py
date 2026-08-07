"""FES loading + MEPSAnd network wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from fes2xyz.fes import FESNetwork, load_fes


def test_load_fes_basic(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    assert grid.ndim == 2
    assert grid.cv_names == ("x", "y")
    assert np.isclose(grid.energy.min(), 0.0)  # energy_offset="min"
    assert grid.source_sha256


def test_load_fes_strips_error_column(tmp_path):
    p = tmp_path / "with_err.dat"
    # 4 columns: x y energy error  -- error must be split off
    np.savetxt(p, np.array([[0.0, 0.0, 1.0, 0.5], [1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 2.0, 0.2]]))
    grid = load_fes(p, cv_names=["x", "y"], has_error_column=True, energy_offset="none")
    assert grid.ndim == 2
    assert grid.error is not None
    assert np.allclose(grid.error, [0.5, 0.1, 0.2])


def test_load_fes_duplicate_rows_raise(tmp_path):
    p = tmp_path / "dup.dat"
    np.savetxt(p, np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]))
    with pytest.raises(ValueError, match="duplicate"):
        load_fes(p, cv_names=["x", "y"])


def test_double_well_minima_and_barrier(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    minima = net.minima()
    barriers = net.barriers()
    assert len(minima) == 2
    assert len(barriers) == 1
    # minima near (-1,0) and (1,0)
    xs = sorted(minima["x"].tolist())
    assert xs[0] == pytest.approx(-1.0, abs=0.11)
    assert xs[1] == pytest.approx(1.0, abs=0.11)
    # saddle near (0,0), energy ~ 1.0
    b = barriers.iloc[0]
    assert b["x"] == pytest.approx(0.0, abs=0.11)
    assert b["y"] == pytest.approx(0.0, abs=0.11)
    assert b["energy"] == pytest.approx(1.0, abs=0.05)


def test_select_basin_by_cv_point(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    a = net.select_basin(cv_point=[-1.0, 0.0])
    b = net.select_basin(cv_point=[1.0, 0.0])
    assert a != b
    # min_id round-trips
    assert net.select_basin(min_id=a) == a
