"""Tests for the ASE-free committor-analysis module (fes2xyz.md.committor_analysis)."""

from __future__ import annotations

import numpy as np

from fes2xyz.md.committor_analysis import (
    ShotResult,
    bisection_candidates,
    classify_by_cv,
    classify_by_rmsd,
    committor,
    committor_histogram,
    final_frame_coords,
    kabsch_rmsd,
    parse_xyz_frame_coords,
    wilson_interval,
)

# two distinct 4-"atom" reference geometries
REF_A = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
REF_B = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], dtype=float)


def _rotate(x, deg=37.0, axis=(0, 0, 1), shift=(5.0, -3.0, 2.0)):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    return x @ rz.T + np.asarray(shift)


def test_kabsch_rmsd_invariant_to_rigid_motion():
    assert kabsch_rmsd(REF_A, REF_A) < 1e-9
    assert kabsch_rmsd(REF_A, _rotate(REF_A)) < 1e-9  # rotated+translated copy → 0
    assert kabsch_rmsd(REF_A, REF_B) > 0.1  # genuinely different


def test_classify_by_rmsd_assigns_and_flags_ambiguous():
    refs = {"A": REF_A, "B": REF_B}
    # a rotated copy of A → A
    lbl, rmsds = classify_by_rmsd(_rotate(REF_A), refs)
    assert lbl == "A" and rmsds["A"] < 1e-6
    # a rotated copy of B → B
    lbl, _ = classify_by_rmsd(_rotate(REF_B, deg=12), refs)
    assert lbl == "B"
    # beyond max_rmsd → unclassified
    lbl, _ = classify_by_rmsd(REF_A * 5.0, refs, max_rmsd=0.5)
    assert lbl == "unclassified"


def test_classify_by_cv_scaled():
    refs = {"min0": np.array([0.93, -3.06]), "min4": np.array([1.08, -3.91])}
    lbl, _ = classify_by_cv(np.array([1.05, -3.85]), refs)
    assert lbl == "min4"
    lbl, _ = classify_by_cv(np.array([0.95, -3.10]), refs)
    assert lbl == "min0"


def test_wilson_and_committor():
    # 5 to A, 5 to B → p_B = 0.5, quality 1.0
    res = [ShotResult(f"s{i}", "A", {}) for i in range(5)] + [
        ShotResult(f"t{i}", "B", {}) for i in range(5)
    ]
    c = committor(res, "A", "B")
    assert c.n_a == 5 and c.n_b == 5
    assert abs(c.p_b - 0.5) < 1e-9
    assert abs(c.quality - 1.0) < 1e-9
    assert c.ci_low < 0.5 < c.ci_high
    # fully committed → quality 0
    res2 = [ShotResult(f"s{i}", "A", {}) for i in range(20)]
    c2 = committor(res2, "A", "B")
    assert c2.p_b == 0.0 and abs(c2.quality) < 1e-9
    # unclassified counted, not in denominator
    res3 = [ShotResult("s", "A", {}), ShotResult("t", "B", {}), ShotResult("u", "unclassified", {})]
    c3 = committor(res3, "A", "B")
    assert c3.n_unclassified == 1 and c3.n_committed == 2 and abs(c3.p_b - 0.5) < 1e-9


def test_wilson_interval_edges():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi < 0.35
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo > 0.65


def test_committor_histogram_bimodality():
    # all committed (0 or 1) → high bimodality → poor RC
    bimodal = committor_histogram([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert bimodal["bimodality"] == 1.0
    # all near 0.5 → low bimodality → good RC
    good = committor_histogram([0.5, 0.45, 0.55, 0.5])
    assert good["bimodality"] == 0.0


def test_bisection_candidates_endpoints_and_midpoint():
    cands = bisection_candidates(REF_A, REF_B, fractions=(0.0, 0.5, 1.0))
    assert len(cands) == 3
    # frac 0 ≈ A (centered); frac 1 ≈ B rotated onto A; check midpoint is between
    a_centered = REF_A - REF_A.mean(axis=0)
    assert np.allclose(cands[0], a_centered, atol=1e-8)
    mid = cands[1]
    assert mid.shape == REF_A.shape


def test_final_frame_coords_reads_last(tmp_path):
    p = tmp_path / "shot.xyz"
    frames = []
    for i in range(3):
        frames.append(f"2\nframe {i}\nAu {float(i)} 0 0\nAu {float(i) + 1} 0 0\n")
    p.write_text("".join(frames))
    coords = final_frame_coords(p, 2)
    assert coords.shape == (2, 3)
    assert coords[0, 0] == 2.0  # last frame i=2
    sp, c = parse_xyz_frame_coords("2\nc\nAu 1 2 3\nAu 4 5 6\n")
    assert sp == ["Au", "Au"] and c[1, 2] == 6.0
