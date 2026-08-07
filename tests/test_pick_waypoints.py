"""The picker's pure helpers (snap + serialize) are testable without a display."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import yaml

# pick_waypoints.py does `from _bootstrap import ...`, so scripts/ must be importable.
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

_SPEC = importlib.util.spec_from_file_location("pick_waypoints", _SCRIPTS / "pick_waypoints.py")
pick = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pick)


def _minima_df():
    return pd.DataFrame({"cluster_id": [0, 1, 2], "x": [-1.0, 0.0, 1.0], "y": [0.0, 0.5, 0.0]})


def test_snap_to_nearest_minimum():
    df = _minima_df()
    spec = pick.snap_waypoint((0.9, 0.05), df, ("x", "y"), snap_to_minimum=True)
    assert spec == {"min_id": 2}
    spec2 = pick.snap_waypoint((-0.95, 0.02), df, ("x", "y"), snap_to_minimum=True)
    assert spec2 == {"min_id": 0}


def test_free_point_not_snapped():
    df = _minima_df()
    spec = pick.snap_waypoint((0.3, 0.4), df, ("x", "y"), snap_to_minimum=False)
    assert spec == {"cv_point": [0.3, 0.4], "snap": False}


def test_waypoints_to_yaml_roundtrip(tmp_path):
    wps = [{"min_id": 0}, {"cv_point": [0.3, 0.4], "snap": False}, {"min_id": 2}]
    out = tmp_path / "wp.yaml"
    pick.waypoints_to_yaml(wps, out)
    loaded = yaml.safe_load(out.read_text())
    assert loaded["waypoints"] == wps
