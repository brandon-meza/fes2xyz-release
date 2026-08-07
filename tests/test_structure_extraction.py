"""Stage B: CV->frame matching and xyz slicing."""

from __future__ import annotations

import pytest

from fes2xyz.io import read_xyz_frame
from fes2xyz.path.pathways import SaddleRecord
from fes2xyz.structure_extraction import (
    colvar_row_to_block,
    extract_structures,
    load_colvar,
    match_frames,
)


def _rec(id_, cv):
    return SaddleRecord(id=id_, type="saddle", cv=tuple(cv), energy=0.0, source_grid_index=-1)


def test_load_colvar_by_name(colvar_and_traj):
    colvar, _, n = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], time_column="time", energy_column="energy")
    assert s.frame.shape[0] == n
    assert s.ndim == 2
    assert s.energy is not None


def test_match_nearest_picks_known_frame(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    # frame 3 sits at (0.3, 3)
    matches = match_frames([_rec("s0", [0.3, 3.0])], s, method="nearest")
    assert matches[0].frame == 3
    assert matches[0].cv_distance == pytest.approx(0.0, abs=1e-6)


def test_sigma_changes_winner(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    # target between frame 0 (0.0,0) and frame 5 (0.5,5). Without scaling the 'coord'
    # axis (0..5) dominates; heavily downweighting coord lets q6 decide.
    target = [0.5, 0.0]
    plain = match_frames([_rec("s", target)], s, method="nearest")[0].frame
    scaled = match_frames([_rec("s", target)], s, method="nearest", sigma=[0.01, 1e6])[0].frame
    assert plain == 0  # coord distance 0 wins
    assert scaled == 5  # q6 distance 0 wins


def test_periodic_wrap(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    # With period 0.6 on q6, target q6=0.55 wraps near frame 0 (q6=0.0); coord huge period.
    m = match_frames([_rec("s", [0.55, 0.0])], s, method="nearest", periodicity=[0.6, 1e9])
    assert m[0].frame == 0


def test_max_distance_flags(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    m = match_frames([_rec("s", [10.0, 10.0])], s, method="nearest", max_distance=1.0)
    assert m[0].flagged is True


def test_min_energy_requires_energy(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column=None)
    with pytest.raises(ValueError, match="requires an energy"):
        match_frames([_rec("s", [0.3, 3.0])], s, method="min_energy", neighborhood=1.0)


def test_min_energy_picks_lowest(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    # big neighborhood -> all frames in ball; energy=-i so lowest energy is frame 5
    m = match_frames([_rec("s", [0.25, 2.5])], s, method="min_energy", neighborhood=100.0)
    assert m[0].frame == 5


def test_colvar_row_to_block():
    assert colvar_row_to_block(10, stride=2, frame0_offset=0) == 5
    assert colvar_row_to_block(11, stride=2, frame0_offset=1) == 5
    with pytest.raises(ValueError, match="align"):
        colvar_row_to_block(11, stride=2, frame0_offset=0)


def test_extract_structures_byte_for_byte(colvar_and_traj, tmp_path):
    colvar, traj, _ = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy")
    recs = [_rec("s0", [0.3, 3.0]), _rec("s1", [0.5, 5.0])]
    matches = match_frames(recs, s, method="nearest")
    manifest = extract_structures(matches, traj, tmp_path / "out", n_atoms=3, extxyz_metadata=False)
    assert len(manifest) == 2
    row = manifest[manifest["saddle_id"] == "s0"].iloc[0]
    written = open(row["structure_file"]).read()
    assert written == read_xyz_frame(traj, 3, 3)  # frame 3 == block 3
    assert row["traj_block"] == 3


def test_walker_size_tags_walkers(colvar_and_traj):
    colvar, _, n = colvar_and_traj  # n = 6 frames
    s = load_colvar(colvar, cv_columns=["q6", "coord"], energy_column="energy", walker_size=3)
    assert list(s.walker_id) == [0, 0, 0, 1, 1, 1]


def test_walker_size_must_divide(colvar_and_traj):
    colvar, _, _ = colvar_and_traj
    with pytest.raises(ValueError, match="multiple of walker_size"):
        load_colvar(colvar, cv_columns=["q6", "coord"], walker_size=4)  # 6 not divisible by 4


def test_alignment_guard(colvar_and_traj, tmp_path):
    colvar, traj, n = colvar_and_traj
    s = load_colvar(colvar, cv_columns=["q6", "coord"])
    matches = match_frames([_rec("s0", [0.3, 3.0])], s, method="nearest")
    # traj has n frames; claim a mismatched COLVAR row count -> guard fires
    with pytest.raises(ValueError, match="Alignment guard failed"):
        extract_structures(matches, traj, tmp_path / "o", n_atoms=3, n_colvar_rows=n + 5)


def test_extract_structures_records_extxyz_energy(tmp_path):
    # extxyz with E= on comment; verify manifest carries frame_E
    traj = tmp_path / "e.xyz"
    traj.write_text(
        "2\nc i=0 time=0.0 E=-1.0\nAu 0 0 0\nAu 1 0 0\n"
        "2\nc i=10 time=10.0 E=-2.0\nAu 0 0 0\nAu 1 0 0\n"
    )
    colvar = tmp_path / "c.dat"
    colvar.write_text("#! FIELDS time q6 coord\n0 0.0 0.0\n1 1.0 1.0\n")
    s = load_colvar(colvar, cv_columns=["q6", "coord"])
    matches = match_frames([_rec("s0", [1.0, 1.0])], s, method="nearest")  # -> frame 1
    manifest = extract_structures(matches, traj, tmp_path / "out", n_atoms=2)
    assert manifest.iloc[0]["frame_E"] == -2.0
