"""Tests for low-level table and xyz IO."""

from __future__ import annotations

import numpy as np
import pytest

from fes2xyz import io as au_io


def test_read_whitespace_table_skips_comments(tmp_path):
    p = tmp_path / "t.dat"
    p.write_text("# a comment\n1 2 3\n\n4 5 6\n")
    arr = au_io.read_whitespace_table(p)
    assert arr.shape == (2, 3)
    assert np.allclose(arr, [[1, 2, 3], [4, 5, 6]])


def test_read_whitespace_table_plumed_header(tmp_path):
    p = tmp_path / "c.dat"
    p.write_text("#! FIELDS time q6 coord\n0.0 0.1 5.0\n1.0 0.2 6.0\n")
    arr = au_io.read_whitespace_table(p)
    assert arr.shape == (2, 3)


def test_parse_plumed_fields(tmp_path):
    p = tmp_path / "c.dat"
    p.write_text("#! FIELDS time q6 coord\n0 1 2\n")
    assert au_io.parse_plumed_fields(p) == ["time", "q6", "coord"]


def test_parse_plumed_fields_absent(tmp_path):
    p = tmp_path / "c.dat"
    p.write_text("0 1 2\n")
    assert au_io.parse_plumed_fields(p) is None


def test_ragged_row_raises(tmp_path):
    p = tmp_path / "t.dat"
    p.write_text("1 2 3\n4 5\n")
    with pytest.raises(ValueError, match="ragged"):
        au_io.read_whitespace_table(p)


def test_count_and_read_xyz_frame_byte_for_byte(colvar_and_traj):
    _, traj, n = colvar_and_traj
    assert au_io.count_xyz_frames(traj, 3) == n
    frame2 = au_io.read_xyz_frame(traj, 2, 3)
    assert frame2.startswith("3\nframe 2\n")
    assert "Au 2.000000" in frame2
    # exactly one block
    assert frame2.count("\n") == 5


def test_read_xyz_frame_atom_count_guard(tmp_path):
    p = tmp_path / "bad.xyz"
    # declares 3 atoms but n_atoms passed will be 4 -> mismatch
    p.write_text("3\nc\nAu 0 0 0\nAu 0 0 0\nAu 0 0 0\n")
    with pytest.raises(ValueError, match="not a multiple|declares"):
        au_io.count_xyz_frames(p, 4)


def test_read_xyz_frame_out_of_range(colvar_and_traj):
    _, traj, n = colvar_and_traj
    with pytest.raises(IndexError):
        au_io.read_xyz_frame(traj, n, 3)


def test_read_extxyz_frame_metadata(tmp_path):
    p = tmp_path / "ext.xyz"
    p.write_text(
        '2\nProperties=species:S:1:pos:R:3 i=10 time=10.0 E=-5.5 pbc="F F F"\n'
        "Au 0 0 0\nAu 1 0 0\n"
        '2\nProperties=... i=20 time=20.0 E=-6.5 pbc="F F F"\n'
        "Au 0 0 0\nAu 1 0 0\n"
    )
    meta = au_io.read_extxyz_frame_metadata(p, 2)
    assert list(meta["frame_index"]) == [0, 1]
    assert np.allclose(meta["i"], [10, 20])
    assert np.allclose(meta["time"], [10.0, 20.0])
    assert np.allclose(meta["E"], [-5.5, -6.5])
