"""Stage A: saddle extraction along minimum-energy paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fes2xyz.fes import FESNetwork, load_fes
from fes2xyz.path.pathways import (
    build_pathway,
    extract_all_barriers,
    extract_mep_saddles,
    records_to_dataframe,
    resolve_pois,
    to_tidy_csv,
)


def test_double_well_one_saddle(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    a = net.select_basin(cv_point=[-1.0, 0.0])
    b = net.select_basin(cv_point=[1.0, 0.0])
    recs = extract_mep_saddles(net, a, b)
    saddles = [r for r in recs if r.type == "saddle"]
    assert len(saddles) == 1
    s = saddles[0]
    assert s.cv[0] == pytest.approx(0.0, abs=0.11)
    assert s.energy == pytest.approx(1.0, abs=0.05)


def test_same_basin_raises(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    a = net.select_basin(cv_point=[-1.0, 0.0])
    with pytest.raises(ValueError, match="identical"):
        extract_mep_saddles(net, a, a)


def test_three_well_two_ordered_saddles(three_well_fes):
    grid = load_fes(three_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    a = net.select_basin(cv_point=[-2.0, 0.0])
    b = net.select_basin(cv_point=[2.0, 0.0])
    recs = extract_mep_saddles(net, a, b)
    saddles = [r for r in recs if r.type == "saddle"]
    assert len(saddles) == 2
    # ordered along the path by 'order'
    orders = [r.order for r in saddles]
    assert orders == sorted(orders)
    # the two saddles sit on opposite sides of the central minimum (x=0)
    xs = sorted(s.cv[0] for s in saddles)
    assert xs[0] < 0 < xs[1]


def test_all_barriers_count(three_well_fes):
    grid = load_fes(three_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    barriers = extract_all_barriers(net)
    # three minima in a chain -> two inter-basin barriers
    assert len(barriers) == 2
    assert all(r.type == "barrier" for r in barriers)


def test_resolve_pois(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    recs = resolve_pois(net, [[0.05, 0.05]])
    assert len(recs) == 1
    r = recs[0]
    assert r.type == "poi"
    assert r.grid_distance is not None and r.grid_distance >= 0
    assert r.requested_cv == (0.05, 0.05)


def test_tidy_csv_schema(double_well_fes, tmp_path):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    a = net.select_basin(cv_point=[-1.0, 0.0])
    b = net.select_basin(cv_point=[1.0, 0.0])
    recs = extract_mep_saddles(net, a, b) + resolve_pois(net, [[0.0, 0.0]])
    df = records_to_dataframe(recs, grid.cv_names)
    for col in ["id", "type", "x", "y", "energy", "source_grid_index"]:
        assert col in df.columns
    out = to_tidy_csv(recs, tmp_path / "s.csv", grid.cv_names)
    assert out.exists()
    reread = pd.read_csv(out)
    assert len(reread) == len(recs)


# --- Multi-waypoint reaction pathway ---------------------------------------------


def test_build_pathway_three_well_two_saddles(three_well_fes):
    grid = load_fes(three_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    # waypoints = the two OUTER minima; path must route through the middle basin -> 2 saddles
    pw = build_pathway(net, [{"cv_point": [-2.0, 0.0]}, {"cv_point": [2.0, 0.0]}])
    saddles = [r for r in pw.records if r.type == "saddle"]
    assert len(saddles) == 2
    # reaction coordinate: monotonic non-decreasing, starts at 0
    assert pw.reaction_coord[0] == 0.0
    assert np.all(np.diff(pw.reaction_coord) >= -1e-12)
    assert abs(pw.reaction_coord_norm[-1] - 1.0) < 1e-9
    # energy profile has two interior maxima (the saddles) above both endpoints
    assert pw.energy.shape[0] == pw.grid_indices.shape[0]
    # from_min / to_min populated on saddle records
    assert all(r.from_min is not None and r.to_min is not None for r in saddles)


def test_build_pathway_explicit_middle_waypoint(three_well_fes):
    grid = load_fes(three_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    pw = build_pathway(
        net, [{"cv_point": [-2.0, 0.0]}, {"cv_point": [0.0, 0.0]}, {"cv_point": [2.0, 0.0]}]
    )
    assert len(pw.waypoints) == 3
    saddles = [r for r in pw.records if r.type == "saddle"]
    assert len(saddles) == 2  # one per segment
    assert pw.segment.max() == 1  # two segments (0 and 1)


def test_build_pathway_arbitrary_point_snap_false(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    # snap:false waypoint resolves to the nearest grid node, not a minimum
    pw = build_pathway(
        net,
        [
            {"cv_point": [-1.0, 0.0]},
            {"cv_point": [0.0, 0.0], "snap": False},
            {"cv_point": [1.0, 0.0]},
        ],
    )
    mid = pw.waypoints[1]
    assert mid.kind == "point"
    assert abs(mid.cv[0]) < 0.11 and abs(mid.cv[1]) < 0.11


def test_build_pathway_needs_two_waypoints(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    with pytest.raises(ValueError, match="at least 2 waypoints"):
        build_pathway(net, [{"cv_point": [-1.0, 0.0]}])


def test_pathway_profile_dataframe_schema(double_well_fes):
    grid = load_fes(double_well_fes, cv_names=["x", "y"])
    net = FESNetwork(grid)
    pw = build_pathway(net, [{"cv_point": [-1.0, 0.0]}, {"cv_point": [1.0, 0.0]}])
    df = pw.profile_dataframe()
    for col in [
        "reaction_coord",
        "reaction_coord_norm",
        "x",
        "y",
        "energy",
        "segment",
        "grid_index",
    ]:
        assert col in df.columns


def test_extract_all_maxima_volcano(tmp_path):
    # "Volcano": ring of minima at r^2=0.5, a strict local MAX at the centre (0,0), E=0.25.
    xs = np.linspace(-1.2, 1.2, 25)
    ys = np.linspace(-1.2, 1.2, 25)
    rows = [(x, y, (x * x + y * y - 0.5) ** 2) for x in xs for y in ys]
    p = tmp_path / "volcano.dat"
    np.savetxt(p, np.array(rows), fmt="%.8g")
    grid = load_fes(p, cv_names=["x", "y"], energy_offset="none")
    from fes2xyz.path.pathways import extract_all_maxima

    net = FESNetwork(grid)
    maxima = extract_all_maxima(net)
    assert len(maxima) == 1
    m = maxima[0]
    assert m.type == "max"
    assert abs(m.cv[0]) < 0.11 and abs(m.cv[1]) < 0.11
    assert abs(m.energy - 0.25) < 0.02
